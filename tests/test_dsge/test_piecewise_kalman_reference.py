"""Filtering and estimation with an occasionally binding constraint against other computations.

``_Reference`` writes a New Keynesian model with a floor on the policy rate in its own
matrices, solves it by trying every spell at the floor and inverts the observables for the
shocks, so its likelihood is exact and owes nothing to the package. With measurement error
the reference is Dynare 7.2 (piecewise Kalman filter, 30 periods); when the floor is out of
reach it is the ordinary Kalman filter.
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from puremacro.dsge import (
    OccBinConstraint, load_mod, solve_differentiable_occbin, solve_multiconstraint_occbin, solve_occbin,
)
from puremacro.dsge.build import ModelError
from puremacro.dsge.estimate import _make_differentiable_occbin_neg_log_posterior, _regime_newton_gains
from puremacro.dsge.occbin import piecewise_kalman_filter, solve_pruned_occbin
from puremacro.dsge.occbin_nonlinear import solve_nonlinear_occbin
from puremacro.dsge.priors import NormalPrior, UniformPrior, log_prior

BETA, KAPPA, PHI, RHO, RHO_U, HORIZON = 0.99, 0.1, 1.5, 0.8, 0.3, 30
SD_G, SD_U, SD_R = 0.3, 0.2, 0.1

MOD = """
var y pi i inot g u; varexo eg eu er;
parameters beta kappa phi rho ibar;
beta = 0.99; kappa = 0.1; phi = 1.5; rho = 0.8; ibar = 1;
model(linear);
  y = y(+1) - (i - pi(+1)) + g;
  pi = beta*pi(+1) + kappa*y + u;
  inot = phi*pi + er;
  {rate}
  g = rho*g(-1) + eg;
  u = 0.3*u(-1) + eu;
end;
shocks; var eg; stderr 0.3; var eu; stderr 0.2; var er; stderr {sd_r}; {noise} end;
varobs {observed};
"""


def _models(*, sd_r=0.0, noise="", observed="y pi", **params):
    text = MOD.replace("{sd_r}", str(sd_r)).replace("{noise}", noise).replace("{observed}", observed)
    return (load_mod(text.replace("{rate}", "i = inot;"), params=params),
            load_mod(text.replace("{rate}", "i = -ibar;"), params=params, strict=False))


class _Reference:
    """The model above, solved by trying every spell at the floor."""

    def __init__(self, ibar, rho=RHO):
        lead, now, lag, shock = (np.zeros((5, 5)) for _ in range(4))
        shock = np.zeros((5, 3))
        now[0], lead[0] = [1, 0, 1, -1, 0], [-1, -1, 0, 0, 0]
        now[1], lead[1] = [-KAPPA, 1, 0, 0, -1], [0, -BETA, 0, 0, 0]
        now[2], shock[2, 2] = [0, -PHI, 1, 0, 0], -1
        now[3, 3], lag[3, 3], shock[3, 0] = 1, -rho, -1
        now[4, 4], lag[4, 4], shock[4, 1] = 1, -RHO_U, -1
        at_floor, no_shock = now.copy(), shock.copy()
        at_floor[2], no_shock[2] = [0, 0, 1, 0, 0], 0
        self.floor, self.rho = -ibar, rho
        self.regimes = [(lead, now, lag, shock, np.zeros(5)),
                        (lead, at_floor, lag, no_shock, np.array([0, 0, ibar, 0, 0]))]
        self.free = np.zeros((5, 5))
        for _ in range(3000):
            self.free = np.linalg.solve(now + lead @ self.free, -lag)
        # Spells at the floor: k periods from period a on.
        self.spells = [(0, 0)] + [(a, k) for a in range(4) for k in range(1, 16)]
        self.known = {}

    def rules(self, spell):
        if spell not in self.known:
            a, k = spell
            P, D, out = self.free, np.zeros(5), []
            for t in range(a + k, -1, -1):
                lead, now, lag, shock, const = self.regimes[a <= t < a + k]
                M = now + lead @ P
                D, R = np.linalg.solve(M, -(lead @ D + const)), np.linalg.solve(M, -shock)
                P = np.linalg.solve(M, -lag)
                out.append((P, D, R))
            self.known[spell] = out[::-1]
        return self.known[spell]

    def path(self, spell, x, e):
        """The path from ``x`` after ``e``, and whether it agrees with ``spell``."""
        rules, X = self.rules(spell), []
        for t in range(HORIZON):
            P, D, R = rules[t] if t < len(rules) else (self.free, np.zeros(5), None)
            x = P @ x + D + (R @ e if t == 0 else 0)
            X.append(x)
        X = np.array(X)
        notional = PHI * X[:, 1]
        notional[0] += e[2]
        at_floor = np.zeros(HORIZON, bool)
        at_floor[spell[0]:sum(spell)] = True
        return X, bool(np.all((notional < self.floor) == at_floor))

    def simulate(self, T, seed, sd_r=0.0, burn=20):
        rng, x, rows = np.random.default_rng(seed), np.zeros(5), []
        for _ in range(T + burn):
            e = rng.standard_normal(3) * [SD_G, SD_U, sd_r]
            x = next(X[0] for X, ok in (self.path(s, x, e) for s in self.spells) if ok)
            rows.append(x)
        return pd.DataFrame(rows[burn:], columns=["y", "pi", "i", "g", "u"])

    def loglik(self, data):
        """Exact likelihood of y and pi without a policy shock, and the dates at the floor."""
        total, x, dates = 0.0, np.zeros(5), []
        for t, obs in enumerate(data[["y", "pi"]].to_numpy()):
            # The state before the first date is unknown; g and u have their
            # unconditional variances at the first one.
            sd = np.array([SD_G, SD_U]) / (np.sqrt(1 - np.array([self.rho, RHO_U]) ** 2) if t == 0 else 1)
            found = []
            for spell in self.spells:
                P, D, R = self.rules(spell)[0]
                e = np.append(np.linalg.solve(R[:2, :2], obs - (P @ x + D)[:2]), 0.0)
                X, ok = self.path(spell, x, e)
                if ok:
                    ll = norm.logpdf(e[:2], 0, sd).sum() - np.log(abs(np.linalg.det(R[:2, :2])))
                    found.append((ll, X[0], spell))
            assert len(found) == 1
            total, x = total + found[0][0], found[0][1]
            dates.append(found[0][2][0] == 0 < found[0][2][1])
        return total, np.array(dates)


# ---------------------------------------------------------------------------
# The filter
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ibar, seed", [(1.0, 3), (0.6, 0), (0.6, 3), (0.5, 7)])
def test_the_likelihood_is_exact_when_the_observables_reveal_the_shocks(ibar, seed):
    """Up to 7.1.1 the first date started from a state that the data of that date had not
    updated: -235.88 instead of -224.82 in the first sample."""
    reference = _Reference(ibar)
    data = reference.simulate(160, seed)
    loglik, at_floor = reference.loglik(data)
    assert at_floor.sum() >= 10
    a, b = _models(ibar=ibar)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = piecewise_kalman_filter(a, {"zlb": b}, data[["y", "pi"]],
                                      constraints={"zlb": OccBinConstraint("i", -ibar, "<")})
    assert res.converged
    assert res.log_likelihood == pytest.approx(loglik, abs=1e-6)
    np.testing.assert_array_equal(np.asarray(res.regime_history) > 0, at_floor)
    np.testing.assert_allclose(res.filtered_states["i"], data["i"], atol=1e-8)


def test_a_constraint_on_the_notional_rate_gives_the_same_likelihood():
    """The regime at the floor replaces i = inot. Solving inot out of that row gave the floor
    itself, so every spell ended at once: another likelihood, and no warning."""
    data = _Reference(0.6).simulate(160, 0)[["y", "pi"]]
    a, b = _models(ibar=0.6)
    one, other = (piecewise_kalman_filter(a, {"zlb": b}, data, constraints={"zlb": c}) for c in (
        OccBinConstraint("i", -0.6, "<"), OccBinConstraint("inot", -0.6, "<")))
    assert one.converged and other.converged
    assert other.log_likelihood == pytest.approx(one.log_likelihood, abs=1e-9)
    np.testing.assert_array_equal(one.regime_history, other.regime_history)


@pytest.mark.parametrize("solve", [
    solve_occbin,
    lambda *args, **kw: solve_multiconstraint_occbin(args[0], {"zlb": args[1]}, kw["shock_sequence"],
                                                     constraints={"zlb": args[2]}, horizon=40),
    lambda *args, **kw: solve_nonlinear_occbin(*args, order=2, **kw),
    lambda *args, **kw: solve_differentiable_occbin(*args, tau=1e-7, **kw),
], ids=["occbin", "multiconstraint", "nonlinear", "differentiable"])
def test_a_constraint_on_the_notional_rate_gives_the_same_path(solve):
    a, b = _models(ibar=0.6)
    shocks = np.zeros((40, 3))
    shocks[0] = [-0.9, -0.3, 0.0]
    paths = [solve(a, b, OccBinConstraint(v, -0.6, "<"), shock_sequence=shocks, horizon=40)
             for v in ("i", "inot")]
    reference = _Reference(0.6)
    X = next(X for X, ok in (reference.path(s, np.zeros(5), shocks[0]) for s in reference.spells) if ok)
    assert (X[:, 2] < -0.6 + 1e-12).sum() >= 3
    for res in paths:
        assert res.converged
        path = res.path if hasattr(res, "path") else res.simulated_path
        np.testing.assert_allclose(path[["y", "pi", "i"]].to_numpy()[:20], X[:20, :3], atol=2e-5)


@pytest.mark.parametrize("solve", [solve_occbin, solve_pruned_occbin], ids=["occbin", "pruned"])
def test_a_constraint_on_a_notional_rate_with_smoothing(solve):
    """inot = 0.7*inot(-1) + ...: up to 7.1.1 the spell was too short and the rate went below its
    floor, with converged=False. The reference tries every spell on the stacked system."""
    text = MOD.replace("{sd_r}", "0").replace("{noise}", "").replace("{observed}", "y pi")
    text = text.replace("inot = phi*pi + er;", "inot = 0.7*inot(-1) + 0.3*phi*pi + er;")
    a = load_mod(text.replace("{rate}", "i = inot;"))
    b = load_mod(text.replace("{rate}", "i = -ibar;"), strict=False)
    T, n = 60, 6                                        # y pi i inot g u
    shocks = np.zeros((40, 3))
    shocks[0] = [-2.0, 0.0, 0.0]
    shocks[3] = [-0.4, 0.1, 0.0]

    def stacked(spell):
        A, rhs = np.zeros((n * T, n * T)), np.zeros(n * T)
        for t in range(T):
            y, pi, i, inot, g, u = range(n * t, n * t + n)
            e = shocks[t] if t < len(shocks) else np.zeros(3)
            A[y, [y, i, g]] = 1, 1, -1
            A[pi, [pi, y, u]] = 1, -KAPPA, -1
            A[i, i] = 1
            A[inot, [inot, pi]] = 1, -0.3 * PHI
            A[g, g], A[u, u], rhs[g], rhs[u] = 1, 1, e[0], e[1]
            if t + 1 < T:
                A[y, [y + n, pi + n]] = -1, -1
                A[pi, pi + n] = -BETA
            if t:
                A[inot, inot - n], A[g, g - n], A[u, u - n] = -0.7, -RHO, -RHO_U
            if spell[0] <= t < sum(spell):
                rhs[i] = -1.0
            else:
                A[i, inot] = -1
        return np.linalg.solve(A, rhs).reshape(T, n)

    exact = []
    for spell in [(0, 0)] + [(s, k) for s in range(6) for k in range(1, 15)]:
        X = stacked(spell)
        at_floor = np.zeros(T, bool)
        at_floor[spell[0]:sum(spell)] = True
        if np.array_equal(X[:, 3] < -1.0, at_floor):
            exact.append(X)
    assert len(exact) == 1 and (exact[0][:, 3] < -1.0).sum() >= 3
    for name in ("i", "inot"):
        res = solve(a, b, OccBinConstraint(name, -1.0, "<"), shock_sequence=shocks, horizon=40)
        assert res.converged
        np.testing.assert_allclose(res.simulated_path[["y", "pi", "i", "inot", "g", "u"]].to_numpy()[:20],
                                   exact[0][:20], atol=1e-6)


@pytest.mark.parametrize("seed, dynare", [(0, -150.3201), (1, -134.5692), (2, -147.8381), (3, -145.7724)])
def test_the_likelihood_with_measurement_error_is_dynares(seed, dynare):
    """Dynare 7.2, estimation(mode_compute=0) with likelihood_piecewise_kalman_filter and a
    uniform prior on [0.79, 0.81] for rho, whose log density is taken out. The samples have
    dates at which two regimes explain the data, whose likelihoods add up, and dates at which
    none agrees with its own path, where the most likely one stays."""
    data = _Reference(0.8).simulate(150, seed, sd_r=SD_R)[["y", "pi", "i"]]
    data += np.random.default_rng(100 + seed).standard_normal((150, 3)) * [0.1, 0.08, 0.05]
    a, b = _models(ibar=0.8, sd_r=SD_R, observed="y pi i",
                   noise="var y; stderr 0.1; var pi; stderr 0.08; var i; stderr 0.05;")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*no sequence of regimes agrees")
        res = piecewise_kalman_filter(a, {"zlb": b}, data)
    assert res.log_likelihood == pytest.approx(dynare, abs=2e-4)


def test_a_rate_observed_at_its_floor_adds_nothing_to_the_likelihood():
    """It is a constant there. Each such date added 11.7 log points up to 7.1.1."""
    data = _Reference(0.8).simulate(150, 1, sd_r=SD_R)[["y", "pi", "i"]]
    at_floor = np.isclose(data["i"], -0.8)
    assert at_floor.sum() == 4
    a, b = _models(ibar=0.8, sd_r=SD_R)
    seen = piecewise_kalman_filter(a, {"zlb": b}, data)
    unseen = piecewise_kalman_filter(a, {"zlb": b}, data.assign(i=data["i"].mask(at_floor)))
    np.testing.assert_array_equal(np.asarray(seen.regime_history) > 0, at_floor)
    assert seen.log_likelihood == pytest.approx(unseen.log_likelihood, abs=1e-8)

    # A value the floor rules out has likelihood zero, and the message names the series.
    data.loc[np.flatnonzero(at_floor)[0], "i"] = -0.85
    with pytest.warns(UserWarning, match=r"cannot produce the value observed for \['i'\]"):
        assert piecewise_kalman_filter(a, {"zlb": b}, data).log_likelihood == -np.inf


def test_a_spell_that_does_not_fit_the_horizon_is_reported():
    data = _Reference(0.6).simulate(160, 0)[["y", "pi"]]
    a, b = _models(ibar=0.6)
    with pytest.warns(UserWarning, match="Raise horizon"):
        assert not piecewise_kalman_filter(a, {"zlb": b}, data, horizon=2).converged


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------

LEVELS = """
var y pi i g; varexo eg eu; parameters rho pistar rstar ystar phi;
rho = 0.8; pistar = 2; rstar = 1; ystar = 10; phi = 1.5;
model(linear);
  y - ystar = y(+1) - ystar - (i - pi(+1) - rstar) + g;
  pi - pistar = 0.99*(pi(+1) - pistar) + 0.1*(y - ystar) + eu;
  {rate}
  g = rho*g(-1) + eg;
end;
initval; y = 10; pi = 2; i = 3; g = 0; end;
shocks; var eg; stderr 0.3; var eu; stderr 0.2; {noise} end;
varobs y pi;
estimated_params;
  rho, 0.75, uniform_pdf, , , 0.1, 0.95;
  pistar, 2.1, normal_pdf, 2, 0.5;
  stderr y, 0.9, uniform_pdf, , , 0.01, 3;
end;
"""


def _levels(noise="", **params):
    text = LEVELS.replace("{noise}", noise)
    return (load_mod(text.replace("{rate}", "i = rstar + pistar + phi*(pi - pistar);"), params=params),
            load_mod(text.replace("{rate}", "i = 0;"), params=params, strict=False))


def _levels_data(seed=0, sd=0.0, T=80):
    a, _ = _levels()
    rng = np.random.default_rng(seed)
    dr = a.decision_rules()
    s, rows = np.zeros(len(a.states)), []
    for _ in range(T):
        x = pd.Series(dr.ghx.to_numpy() @ s + dr.ghu.to_numpy() @ (rng.standard_normal(2) * [0.3, 0.2]),
                      index=dr.ghx.index)
        s = x[list(a.states)].to_numpy()
        rows.append(x[["y", "pi"]] + a.steady_state[["y", "pi"]] + sd * rng.standard_normal(2))
    return pd.DataFrame(rows).reset_index(drop=True)


def test_data_are_read_with_the_steady_state_in_them():
    a, b = _levels()
    data = _levels_data()
    deviations = data - a.steady_state[["y", "pi"]]
    floor = {"zlb": OccBinConstraint("i", -3.0, "<")}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        levels = piecewise_kalman_filter(a, {"zlb": b}, data, constraints=floor)
        given = piecewise_kalman_filter(a, {"zlb": b}, deviations, constraints=floor, prefilter=True)
    assert levels.log_likelihood == pytest.approx(given.log_likelihood, abs=1e-8)
    with pytest.warns(UserWarning, match=r"centred near zero for y \(10\), pi \(2\).*prefilter=True"):
        piecewise_kalman_filter(a, {"zlb": b}, deviations, constraints=floor)


@pytest.mark.parametrize("sd", [0.0, 0.1], ids=["exact", "with error"])
def test_a_bounded_rate_in_deviations_is_reported(sd):
    """y and pi have a steady state of zero, so only the rate can show the unit. The one message
    sent the user to the constraints and their thresholds, which are right."""
    text = MOD.replace("{sd_r}", "0.1").replace("{noise}", "").replace("{observed}", "y pi i")
    text = text.replace("inot = phi*pi + er;", "inot = ibar + phi*pi + er;")
    text = text.replace("i - pi(+1))", "i - ibar - pi(+1))").replace("shocks;", "initval; y = 0; pi = 0; i = 1; inot = 1; g = 0; u = 0; end;\nshocks;")
    a, b = load_mod(text.replace("{rate}", "i = inot;")), load_mod(text.replace("{rate}", "i = 0;"), strict=False)
    assert a.steady_state["i"] == pytest.approx(1.0) and a.steady_state["pi"] == pytest.approx(0.0)
    deviations = _Reference(1.0).simulate(120, 3, sd_r=0.1)[["y", "pi", "i"]]
    assert np.isclose(deviations["i"], -1.0).sum() >= 3
    deviations += sd * np.random.default_rng(0).standard_normal((120, 3))
    noise = dict(H=sd ** 2 * np.eye(3))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message=".*no sequence of regimes agrees")
        levels = piecewise_kalman_filter(a, {"zlb": b}, deviations + [0, 0, 1], **noise)
        given = piecewise_kalman_filter(a, {"zlb": b}, deviations, prefilter=True, **noise)
    assert given.log_likelihood == pytest.approx(levels.log_likelihood, abs=1e-8)
    with pytest.warns(UserWarning, match=r"of the 120 observations of i lie below its bound of 0 .*prefilter=True"):
        piecewise_kalman_filter(a, {"zlb": b}, deviations, **noise)


def test_a_threshold_in_levels_is_reported():
    a, b = _levels()
    data = _levels_data()
    with pytest.warns(UserWarning, match=r"i < 0, but the constrained model puts the bound at i = -3\b.*threshold=-3"):
        piecewise_kalman_filter(a, {"zlb": b}, data, constraints={"zlb": OccBinConstraint("i", 0.0, "<")})
    a, b = _models(ibar=0.6)
    shocks = np.array([0.1, 0.0, 0.0])
    for name in ("i", "inot"):
        with pytest.warns(UserWarning, match=rf"puts the bound at {name} = -0\.6"):
            solve_occbin(a, b, OccBinConstraint(name, -0.5, "<"), shocks)


def test_every_regime_is_linearised_at_the_steady_state_of_the_reference():
    """The constrained model has a steady state of its own, y = 1.55. With z = y^2 its
    Jacobian there is not the one at y = 1, and the binding dates used it."""
    text = """
    var y z r; varexo e; parameters rho; rho = 0.6;
    model;
      y = 1 + rho*(y(-1) - 1) + 0.05*(z - 1) - 0.5*(r(-1) - 1) + e;
      z = y^2;
      RATE
    end;
    initval; y = 1; z = 1; r = 1; end;
    shocks; var e; stderr 0.1; end;"""
    a = load_mod(text.replace("RATE", "r = z;"))
    b = load_mod(text.replace("RATE", "r = 0.7;"), strict=False)
    assert abs(b.steady_state["y"] - 1) > 0.1
    shocks = np.zeros((30, 1))
    shocks[0] = -0.4
    res = solve_occbin(a, b, OccBinConstraint("r", -0.3, "<"), shocks, horizon=30)
    y = r = 0.0
    for t in range(6):
        y = (0.6 * y - 0.5 * r + shocks[t, 0]) / 0.9
        r = max(2 * y, -0.3)
        np.testing.assert_allclose(res.simulated_path.iloc[t], [y, 2 * y, r], atol=1e-9)


# ---------------------------------------------------------------------------
# Estimation
# ---------------------------------------------------------------------------

_QUICK = dict(mode_compute="none", n_draws=2, n_chains=1, burn_in=1)
_NOISE = "var y; stderr 0.4; var pi; stderr 0.3;"


def _log_posterior(model, data, **options):
    """At the starting values, which is what mode_compute="none" reports."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.estimate(data, **_QUICK, **options).log_post_mode


@pytest.mark.parametrize("noise, options", [
    ("", {}),
    (_NOISE, {}),
    (_NOISE, dict(measurement_error={})),
    ("", dict(measurement_error={"pi": 0.7})),
    (_NOISE, dict(priors=None)),                       # the estimated_params block, with stderr y
    (_NOISE, dict(prefilter=True)),
    (_NOISE, dict(ridge=0.05)),
    (_NOISE, dict(observation_trends={"y": 0.02})),
], ids=["no error", "declared", "switched off", "given", "estimated", "deviations", "ridge", "trend"])
@pytest.mark.parametrize("how", ["constraints", "constraint"])
def test_with_the_floor_out_of_reach_the_posterior_is_the_linear_one(noise, options, how):
    """The interest rate is about 3 and the floor is at zero, five standard deviations away.
    The measurement error, the options and the constant used to be left out unsaid, and
    ``constraint=`` switched to another likelihood."""
    a, b = _levels(noise)
    data = _levels_data(sd=0.35)
    if options.get("prefilter"):
        data = data - a.steady_state[["y", "pi"]]
    options = dict(priors={"rho": UniformPrior(0.1, 0.95), "pistar": NormalPrior(2.0, 0.5)}) | options
    options["initial_params"] = {"rho": 0.75, "pistar": 2.1}
    floor = OccBinConstraint("i", -3.0, "<")
    want = _log_posterior(a, data, method="kalman", **options)
    got = _log_posterior(a, data, method="piecewise_kalman", m_constrained_dict={"zlb": b},
                         **{how: floor if how == "constraint" else {"zlb": floor}}, **options)
    assert got == pytest.approx(want, abs=1e-6)


def test_a_floor_that_depends_on_the_parameters_moves_with_them():
    """The threshold is -ibar at the calibration, ibar = 1, and the draw has ibar = 0.6."""
    reference = _Reference(0.6)
    data = reference.simulate(160, 0)[["y", "pi"]]
    a, b = _models(ibar=1.0)
    prior = {"ibar": UniformPrior(0.1, 2.0)}
    options = dict(method="piecewise_kalman", priors=prior, initial_params={"ibar": 0.6},
                   m_constrained_dict={"zlb": b})
    want = reference.loglik(data)[0] + log_prior({"ibar": 0.6}, prior)
    for name in ("i", "inot"):
        got = _log_posterior(a, data, constraints={"zlb": OccBinConstraint(name, -1.0, "<")}, **options)
        assert got == pytest.approx(want, abs=1e-6)


@pytest.mark.parametrize("how", ["estimated", "fixed"])
@pytest.mark.parametrize("name", ["i", "inot", None], ids=["on i", "on inot", "auto-detected"])
def test_a_parameter_of_the_constrained_model_alone(how, name):
    """A lower bound to estimate, declared only in the file that uses it. The answer is that of
    the model with the bound in both files, and the exact likelihood with the floor there."""
    data = _Reference(0.6).simulate(160, 0)[["y", "pi"]]
    text = MOD.replace("{sd_r}", "0").replace("{noise}", "").replace("{observed}", "y pi")
    elb = text.replace("rho ibar;", "rho ibar elb;").replace("ibar = 1;", "ibar = 1; elb = -1;")
    both, reference = (load_mod(t.replace("{rate}", "i = inot;")) for t in (elb, text))
    bound = load_mod(elb.replace("{rate}", "i = elb;"), strict=False)
    assert "elb" not in reference._params
    prior = {"rho": UniformPrior(0.5, 0.95)} | ({"elb": NormalPrior(-0.8, 0.2)} if how == "estimated" else {})
    options = dict(method="piecewise_kalman", priors=prior, m_constrained_dict={"zlb": bound},
                   constraints={"zlb": OccBinConstraint(name, -1.0, "<")} if name else None)
    options |= (dict(initial_params={"rho": 0.8, "elb": -0.6}) if how == "estimated"
                else dict(initial_params={"rho": 0.8}, fixed_params={"elb": -0.6}))
    want = _Reference(0.6).loglik(data)[0] + log_prior({"rho": 0.8, "elb": -0.6}, prior)
    assert _log_posterior(both, data, **options) == pytest.approx(want, abs=1e-6)
    assert _log_posterior(reference, data, **options) == pytest.approx(want, abs=1e-6)


def test_estimation_reports_what_the_filter_could_not_verify():
    data = _Reference(0.6).simulate(60, 0)[["y", "pi"]]
    a, b = _models(ibar=0.6)
    options = dict(method="piecewise_kalman", priors={"rho": UniformPrior(0.5, 0.95)},
                   initial_params={"rho": 0.8}, m_constrained_dict={"zlb": b}, **_QUICK)
    with pytest.warns(UserWarning, match="Raise horizon"):
        a.estimate(data, horizon=2, **options)
    with pytest.warns(UserWarning, match="puts the bound at i = -0.6"):
        a.estimate(data, constraints=OccBinConstraint("i", -0.2, "<"), **options)


@pytest.mark.parametrize("options, error, message", [
    (dict(method="piecewise_kalman", tolerance=1e-3), TypeError, r"no options \['tolerance'\]; it takes"),
    (dict(method="piecewise_kalman", measurement_error={"i": 0.1}), ValueError, "not among the observables"),
    (dict(method="piecewise_kalman", priors={"SE_nothing": UniformPrior(0.1, 1.0)}), ModelError, "SE_nothing"),
    (dict(method="piecewise_kalman", priors={"elb": UniformPrior(0.1, 1.0)}), ModelError,
     r"\['elb'\], which are neither parameters of the reference or the constrained model"),
    (dict(method="piecewise_kalman", fixed_params={"elb": 0.1}), ValueError, r"fixed_params names \['elb'\]"),
    (dict(method="piecewise_kalman", m_constrained_dict=None), ValueError, "needs the constrained model"),
    (dict(method="piecewise_kalman", m_constrained_dict=None, occbin_regimes=[OccBinConstraint("i", -0.6)]),
     ValueError, "needs the constrained model"),
    (dict(method="kalman"), ValueError, "has no occasionally binding constraints"),
    (dict(method="nuts", constraints=[OccBinConstraint("i", -0.6)] * 2), ValueError, "takes one"),
])
def test_what_an_estimation_with_a_constraint_cannot_use_is_an_error(options, error, message):
    a, b = _models(ibar=0.6)
    data = _Reference(0.6).simulate(40, 0)[["y", "pi"]]
    options = dict(priors={"rho": UniformPrior(0.5, 0.95)}, m_constrained_dict={"zlb": b},
                   constraints={"zlb": OccBinConstraint("i", -0.6, "<")}) | options
    with pytest.raises(error, match=message):
        a.estimate(data, **_QUICK, **options)


def test_the_smooth_likelihood_has_the_constant_and_each_measurement_error():
    """NUTS with constraint=: the data are normal around the path plus the steady state."""
    a, b = _levels("var y; stderr 0.4;")
    shocks = np.random.default_rng(0).standard_normal((20, 2)) * [0.6, 0.4]
    shocks[3, 0] = -2.5
    data = _levels_data(T=20)
    floor = OccBinConstraint("i", -3.0, "<")
    path = solve_differentiable_occbin(a, b, floor, shock_sequence=shocks, tau=0.01, horizon=20).simulated_path
    assert path["i"].min() < -2.9
    prior = {"rho": UniformPrior(0.1, 0.95), "ME_pi": UniformPrior(0.01, 2.0)}
    mean = path[["y", "pi"]].to_numpy() + [10, 2]
    want = norm.logpdf(data, mean, [0.4, 0.5]).sum() + log_prior({"rho": 0.8, "ME_pi": 0.5}, prior)
    for constrained in (b, None):      # None: the floor replaces the policy rule, not the Euler equation
        f = _make_differentiable_occbin_neg_log_posterior(
            data, a, floor, constrained, prior, ["rho", "ME_pi"], None, ["y", "pi"], shock_sequence=shocks)
        assert -f(np.array([0.8, 0.5])) == pytest.approx(want, abs=1e-8)
    with pytest.warns(UserWarning, match="takes the shocks as given and none were"):
        _make_differentiable_occbin_neg_log_posterior(data, a, floor, b, prior, ["rho", "ME_pi"], None, ["y", "pi"])


def test_the_smooth_likelihood_with_a_bound_declared_only_in_the_constrained_model():
    text = MOD.replace("{sd_r}", "0").replace("{noise}", "").replace("{observed}", "y pi")
    a = load_mod(text.replace("{rate}", "i = inot;"))
    b = load_mod(text.replace("rho ibar;", "rho ibar elb;").replace("ibar = 1;", "elb = -1;")
                 .replace("{rate}", "i = elb;"), strict=False)
    shocks = np.zeros((20, 3))
    shocks[0] = [-0.9, -0.3, 0.0]
    X = next(X for X, ok in (_Reference(0.6).path(s, np.zeros(5), shocks[0]) for s in _Reference(0.6).spells) if ok)
    prior = {"elb": UniformPrior(-2.0, 0.0)}
    f = _make_differentiable_occbin_neg_log_posterior(
        pd.DataFrame(X[:20, :2], columns=["y", "pi"]), a, OccBinConstraint("i", -1.0), b, prior, ["elb"], None,
        ["y", "pi"], shock_sequence=shocks, tau=1e-6)
    exact = norm.logpdf(np.zeros(40), 0, 0.05).sum() + log_prior({"elb": -0.6}, prior)
    assert -f(np.array([-0.6])) == pytest.approx(exact, abs=1e-3)
    assert -f(np.array([-0.7])) < exact - 1


@pytest.mark.parametrize("seed, case", [(14, "slack at the end"), (12, "at the floor at the end"), (0, "no path")])
def test_a_smooth_path_that_does_not_converge_has_no_likelihood(seed, case):
    """NUTS with constraint= knows every shock from the first date. With shocks at many dates the
    weights may not settle: in the last case an output of 6e8 went into the likelihood unsaid."""
    text = MOD.replace("{sd_r}", "0").replace("{noise}", "").replace("{observed}", "y pi")
    text = text.replace("y = y(+1) - (i - pi(+1)) + g;", "1.4*y = y(+1) + 0.4*y(-1) - 0.6*(i - pi(+1)) + g;")
    text = text.replace("pi = beta*pi(+1) + kappa*y + u;", "1.3*pi = beta*pi(+1) + 0.3*pi(-1) + kappa*y + u;")
    text = text.replace("inot = phi*pi + er;", "inot = 0.7*i(-1) + 0.5*pi + er;")
    a = load_mod(text.replace("{rate}", "i = inot;"), params={"ibar": 1.2})
    b = load_mod(text.replace("{rate}", "i = -ibar;"), params={"ibar": 1.2}, strict=False)
    floor = OccBinConstraint("i", -1.2, "<")
    shocks = np.random.default_rng(seed).standard_normal((60, 3)) * [0.35, SD_U, 0.0]
    short, long = (solve_differentiable_occbin(a, b, floor, shock_sequence=shocks, horizon=T) for T in (60, 100))
    data = pd.DataFrame(np.zeros((60, 2)), columns=["y", "pi"])
    options = dict(method="nuts", constraint=floor, m_constrained_dict=b, priors={"rho": UniformPrior(0.5, 0.95)},
                   initial_params={"rho": 0.8}, shock_sequence=shocks)
    if case == "no path":
        assert not short.converged and not long.converged and short.simulated_path["y"].abs().max() > 1e6
        with pytest.raises(ValueError, match="no likelihood at the starting point.*did not converge.*piecewise_kalman"):
            _log_posterior(a, data, **options)
        return
    assert short.converged == (case == "slack at the end") and long.converged
    path = (short if short.converged else long).simulated_path[["y", "pi"]].to_numpy()[:60]
    want = norm.logpdf(path, 0, 0.05).sum() + log_prior({"rho": 0.8}, options["priors"])
    assert np.abs(path).max() < 10
    assert _log_posterior(a, data, **options) == pytest.approx(want, abs=1e-6)


def test_the_equation_a_floor_replaces_is_not_guessed():
    text = MOD.replace("{sd_r}", "0.1").replace("{noise}", "").replace("{observed}", "y pi")
    a = load_mod(text.replace("{rate}", "i = inot;").replace("g = rho*g(-1) + eg;", "g = rho*g(-1) + 0.01*i + eg;"))
    data = pd.DataFrame(np.zeros((20, 2)), columns=["y", "pi"])
    with pytest.raises(ValueError, match="not clear which equation"):
        _make_differentiable_occbin_neg_log_posterior(
            data, a, OccBinConstraint("i", -1.0), None, {"rho": UniformPrior(0.1, 0.95)}, ["rho"], None, ["y", "pi"])


def test_a_jump_of_the_likelihood_at_the_mode_does_not_set_the_scale_of_the_proposal():
    """The posterior is N(0, 0.2^2) and a date enters the bound at the mode, which costs 0.3
    points. Short steps read that as a curvature of thousands, the proposal was as narrow and
    the chain stayed where it began: a wrong posterior with a usual acceptance rate."""
    def neg_log_post(x):
        return 0.5 * float(x[0] / 0.2) ** 2 + 0.3 * (x[0] > 0)

    _, _, steps = _regime_newton_gains(neg_log_post, np.zeros(1), np.array([1.0]))
    curvature = (neg_log_post([2 * steps[0]]) - 2 * neg_log_post([0.0]) + neg_log_post([-2 * steps[0]])) / (2 * steps[0]) ** 2
    assert 1 / 0.2 ** 2 <= curvature < 1.5 / 0.2 ** 2


# ---------------------------------------------------------------------------
# The guide
# ---------------------------------------------------------------------------


def test_the_example_of_the_guide_recovers_the_parameters_behind_its_data(tmp_path, monkeypatch, capsys):
    """Run as printed, from an empty folder. The Spanish page has the same code."""
    docs = Path(__file__).resolve().parents[2] / "docs"
    blocks = []
    for page in ("dsge_higher_order.md", "es/dsge_higher_order.md"):
        section = (docs / page).read_text(encoding="utf-8").split("\n### 4.3 ")[1].split("\n---\n")[0]
        blocks += re.findall(r"```python\n(.*?)```", section, flags=re.S)
    english, spanish = blocks
    assert re.sub(r"\s*(#|//).*", "", english) == re.sub(r"\s*(#|//).*", "", spanish)
    monkeypatch.chdir(tmp_path)
    space: dict = {}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        exec(compile(english, "guide", "exec"), space)
    assert capsys.readouterr().out.startswith("21\n")
    summary = space["res_est"].summary()
    for name, true in {"rho": 0.8, "phi": 1.5, "SE_e_g": 0.8}.items():
        assert summary.loc[name, "q5"] < true < summary.loc[name, "q95"]
        assert abs(summary.loc[name, "mean"] - true) < summary.loc[name, "std"]
    assert not list(tmp_path.iterdir())


_LOCAL_LEVEL = """
var x z y r; varexo e v; parameters rho; rho = 0.5;
model(linear); x = rho*x(-1) + e; z = z(-1) + v; y = x + z; r = {rate}; end;
initval; x = 0; z = {level}; y = {level}; r = {bound}; end;
shocks; var e; stderr 0.8; var v; stderr {sd}; end; varobs y;
"""


def test_the_warning_about_a_unit_root_says_that_the_estimates_depend_on_the_level():
    """The filter starts with a variance of 10 around the level of the model. Data that start far
    from it look like a large shock to the trend, and the likelihood then prefers a large one."""
    rng = np.random.default_rng(21)
    data = pd.DataFrame({"y": 100.0 + np.cumsum(0.6 * rng.standard_normal(80)) + rng.standard_normal(80)})

    def gain(level):
        """What a standard deviation of 5 for the trend gains over the true one, 0.6."""
        out = []
        for sd in (5.0, 0.6):
            reference = load_mod(_LOCAL_LEVEL.format(rate="0.5*x", bound=0, level=level, sd=sd))
            at_floor = load_mod(_LOCAL_LEVEL.format(rate="-50", bound=-50, level=level, sd=sd), strict=False)
            with pytest.warns(UserWarning, match=r"a variance of 10 .* estimates change too, .* set the "
                                                 r"level of the model near the first observations"):
                out.append(piecewise_kalman_filter(
                    reference, {"floor": at_floor}, data, varobs=["y"],
                    constraints={"floor": OccBinConstraint("r", -50.0, "<")}).log_likelihood)
        return out[0] - out[1]

    assert gain(100.0) < -20.0
    assert gain(0.0) > 20.0
