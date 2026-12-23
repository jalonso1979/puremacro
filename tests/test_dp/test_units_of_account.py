"""CRRA households are homothetic: measuring money in another unit rescales every choice.

With u(c) = (c^(1-gamma) - 1)/(1-gamma), multiplying income and the asset grid
by S multiplies optimal consumption and assets by S and changes nothing else.
The reference for the economy in units of S is therefore the same economy at
S = 1, plus the exact power form of utility that has no additive constant.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from puremacro import dp
from puremacro.dp import crra

N = 80


def _saver(S, gamma, reward="crra(c, gamma)", n=N):
    m = dp.Model("saver")
    m.parameters(beta=0.96, gamma=gamma, r=0.02, w=S)
    m.exogenous("z", dp.AR1(rho=0.9, sigma=0.15, n=3, method="rouwenhorst"))
    m.state("a", S * 40 * np.linspace(0, 1, n) ** 2)
    m.local("c = (1 + r)*a + w*exp(z) - a(+1)")
    m.reward(reward)
    m.subject_to("c > 0")
    return m


def _best_reply_value(sol, S, gamma):
    """Value of the reported policy from the linear system V = u + beta P V, by dense algebra."""
    a, z, P = sol.grids["a"], sol.grids["z"], sol.P
    pol = sol.raw.policy_aprime
    c = 1.02 * a[:, None] + S * np.exp(z) - a[pol]
    u = (c ** (1 - gamma) - 1) / (1 - gamma)
    n, k = c.shape
    T = np.zeros((n * k, n * k))
    for i in range(n):
        for j in range(k):
            T[i * k + j, pol[i, j] * k:(pol[i, j] + 1) * k] = P[j]
    return np.linalg.solve(np.eye(n * k) - 0.96 * T, u.ravel()).reshape(n, k)


@pytest.mark.parametrize("method", ["vfi", "policy_iteration"])
@pytest.mark.parametrize("gamma,S", [(3.0, 1e6), (4.0, 5e4), (4.0, 1e8), (5.0, 1e4)])
def test_grid_policies_do_not_depend_on_the_currency_unit(gamma, S, method):
    base = _saver(1.0, gamma).solve(method=method)
    # A tolerance that already allows for the size of utility must work too.
    for tol in (1e-8, 1e-8 * S ** (1 - gamma)):
        sol = _saver(S, gamma).solve(method=method, tol=tol)
        np.testing.assert_array_equal(sol.raw.policy_aprime, base.raw.policy_aprime)
        np.testing.assert_allclose(sol.mean("a") / S, base.mean("a"), rtol=1e-10)


def test_value_keeps_the_declared_normalisation():
    # sol.V is the value of (c^(1-gamma) - 1)/(1-gamma), constant included.
    for gamma in (0.5, 1.05, 2.0, 4.0):
        sol = _saver(1.0, gamma, n=30).solve(tol=1e-11)
        np.testing.assert_allclose(sol.V, _best_reply_value(sol, 1.0, gamma), rtol=1e-9)
        assert sol.raw.V is sol.V


def test_constant_stays_when_a_choice_weights_it():
    # d*crra(c, gamma) with d in {1, 2}: at c < 1 utility is negative, so d = 1
    # is optimal, and at c > 1 it is positive and d = 2 is. Dropping the constant
    # -1/(1-gamma) would make c^(1-gamma)/(1-gamma) negative everywhere and
    # select d = 1 at every wealth level.
    m = dp.Model("weights")
    m.parameters(beta=0.5, gamma=3.0)
    m.state("a", np.array([0.5, 2.0]))
    m.discrete("d", [1.0, 2.0])
    m.local("c = a")
    m.reward("d*crra(c, gamma)")
    m.subject_to("a(+1) == a")
    sol = m.solve(distribution=False)
    np.testing.assert_array_equal(sol.policy("d").ravel(), [1.0, 2.0])
    u = (np.array([0.5, 2.0]) ** -2.0 - 1) / -2.0
    np.testing.assert_allclose(sol.V.ravel(), np.array([1.0, 2.0]) * u / 0.5, rtol=1e-7)


def test_shock_weighted_constant_enters_the_value_by_state():
    # A taste shifter exp(z) multiplies utility. V must solve the Bellman
    # equation with the declared payoff state by state.
    m = _saver(1.0, 3.0, reward="exp(z)*crra(c, gamma) - 0.3", n=25)
    sol = m.solve(tol=1e-12)
    a, z = sol.grids["a"], sol.grids["z"]
    c = 1.02 * a[None, :, None] + np.exp(z) - a[:, None, None]
    with np.errstate(all="ignore"):
        u = np.where(c > 0, np.exp(z) * (c ** -2.0 - 1) / -2.0 - 0.3, -np.inf)
    best = (u + 0.96 * (sol.V @ sol.P.T)[:, None, :]).max(axis=0)
    np.testing.assert_allclose(sol.V, best, atol=1e-9)


def test_life_cycle_value_and_policy_in_large_units():
    def life(S):
        m = dp.Model("life")
        m.parameters(beta=0.95, gamma=5.0, r=0.03, w=S)
        m.state("a", S * np.linspace(0.0, 4.0, 41))
        m.local("c = (1 + r)*a + w - a(+1)", "u = crra(c, gamma)")
        m.reward("u")
        m.subject_to("c > 0")
        m.horizon(4, survival=[1.0, 0.9, 0.8, 0.5])
        return m.solve()

    base, sol = life(1.0), life(1e5)
    np.testing.assert_array_equal(sol.raw.policy_aprime, base.raw.policy_aprime)
    # Last age: consume everything, V = u(c) with the constant.
    a = base.grids["a"]
    np.testing.assert_allclose(base.V[-1, :, 0], ((1.03 * a + 1) ** -4.0 - 1) / -4.0, rtol=1e-13)
    # First age, wealth a, from the declared recursion with survival.
    c0 = base.policy("c")[0, :, 0]
    nxt = np.interp(base.policy("a(+1)")[0, :, 0], a, base.V[1, :, 0])
    np.testing.assert_allclose(base.V[0, :, 0], (c0 ** -4.0 - 1) / -4.0 + 0.95 * nxt, rtol=1e-12)


def test_egm_and_hjb_values_carry_the_constant():
    egm = _saver(1.0, 4.0, n=60).solve("egm", tol=1e-12)
    w = egm.raw
    a = egm.grids["a"]
    u = (w.c ** -3.0 - 1) / -3.0
    ev = egm.V @ egm.P.T
    cont = np.stack([np.interp(w.aprime[:, j], a, ev[:, j]) for j in range(3)], axis=1)
    np.testing.assert_allclose(egm.V, u + 0.96 * cont, rtol=1e-10)

    m = dp.Model("ct")
    m.parameters(rho=0.05, gamma=3.0, r=0.03, w=1.0)
    m.exogenous("e", dp.Jump([0.2, 1.0], np.array([[-0.1, 0.1], [0.1, -0.1]])))
    m.state("a", np.linspace(0.0, 20.0, 80))
    m.control("c")
    m.drift("a", "r*a + w*e - c")
    m.reward("crra(c, gamma)")
    hjb = m.solve()
    # rho*V = u(c) + (generator) V, with the generator of the reported policy
    # (assets fastest) and the declared utility.
    flow = (hjb.raw.c_policy ** -2.0 - 1) / -2.0
    v = hjb.V.ravel(order="F")
    np.testing.assert_allclose(0.05 * v - hjb.raw.A_generator @ v, flow.ravel(order="F"), atol=1e-7)


def test_crra_formula_is_unchanged():
    c = np.array([0.5, 1.0, 2.0])
    np.testing.assert_allclose(crra(c, 3.0), (c ** -2.0 - 1) / -2.0, rtol=1e-15)
    np.testing.assert_allclose(crra(c, 1.0), np.log(c), rtol=1e-15)
    # Second-order expansion around log utility: log c + h log(c)^2/2, h = 1 - gamma.
    np.testing.assert_allclose(crra(c, 1 + 1e-9), np.log(c) - 1e-9 * np.log(c) ** 2 / 2, rtol=1e-15, atol=1e-18)
    with np.errstate(divide="ignore"):
        assert np.all(np.isneginf(crra(np.array([0.0, -1.0]), 2.0)))


def test_consumption_equivalents_survive_currency_units():
    # Scaling consumption by 1.12 for ever is worth 12% by definition. The value
    # of the constant path c is u(c)/(1-beta), and only differences of order
    # c^(1-gamma) = 1e-15 distinguish the two paths.
    from types import SimpleNamespace

    from puremacro.dp.economy import _cev, _value_level
    from puremacro.vfi._scale import crra_net

    for gamma in (0.5, 1.0, 1.05, 2.0, 4.0):
        m = SimpleNamespace(gamma=gamma, beta=0.96)
        for scale in (1e-6, 1.0, 1e5):
            c = scale * np.array([0.5, 1.0, 3.0])
            np.testing.assert_allclose(_cev(m, crra_net(1.12 * c, gamma) / 0.04, crra_net(c, gamma) / 0.04),
                                       12.0, rtol=1e-9)
        c = np.array([0.5, 1.0, 3.0])
        np.testing.assert_allclose(crra_net(c, gamma) / 0.04 + _value_level(m), crra(c, gamma) / 0.04, rtol=1e-13, atol=1e-12)


# ---------------------------------------------------------------- stopping rules
@pytest.mark.parametrize("backend", ["numpy", "numba"])
@pytest.mark.parametrize("gamma,S", [(4.0, 5e4), (2.0, 1e6), (0.5, 1e-6), (4.0, 1e-4)])
def test_vfi_stops_at_the_same_policy_in_any_unit(gamma, S, backend):
    # A power reward written by the user has no additive constant: only the
    # stopping rule can make the answer depend on S.
    if backend == "numba":
        pytest.importorskip("numba")
    reward = "c^(1 - gamma)/(1 - gamma)"
    base = _saver(1.0, gamma, reward).solve(method="policy_iteration")
    sol = _saver(S, gamma, reward).solve(backend=backend)
    np.testing.assert_array_equal(sol.raw.policy_aprime, base.raw.policy_aprime)
    assert sol.validate().passed


@pytest.mark.parametrize("S", [1e-9, 1e-6, 1e8])
def test_egm_stops_at_the_same_policy_in_any_unit(S):
    base = _saver(1.0, 2.0).solve("egm", tol=1e-11)
    sol = _saver(S, 2.0).solve("egm")
    np.testing.assert_allclose(sol.raw.aprime / S, base.raw.aprime, atol=1e-6)
    np.testing.assert_allclose(sol.mean("a") / S, base.mean("a"), rtol=1e-7)


@pytest.mark.parametrize("S", [1e-6, 1e6])
def test_discrete_choice_egm_in_any_unit(S):
    def worker(S):
        m = dp.Model("worker")
        m.parameters(beta=0.95, gamma=2.0, r=0.02, w=S, chi=0.3 / S)
        m.exogenous("z", dp.Markov([-0.3, 0.3], [[0.8, 0.2], [0.2, 0.8]]))
        m.state("a", S * 15 * np.linspace(0, 1, 60) ** 2)
        m.discrete("h", [0.0, 1.0])
        m.local("c = (1 + r)*a + w*(0.4 + 0.6*h)*exp(z) - a(+1)")
        m.reward("crra(c, gamma) - chi*h")
        m.subject_to("c > 0")
        return m

    base, sol = worker(1.0).solve("egm", tol=1e-10), worker(S).solve("egm")
    np.testing.assert_array_equal(sol.raw.policy_d, base.raw.policy_d)
    np.testing.assert_allclose(sol.raw.aprime / S, base.raw.aprime, atol=1e-5)


@pytest.mark.parametrize("gamma,S", [(2.0, 1e8), (4.0, 5e4), (4.0, 1e-6), (1.0, 1e-6)])
def test_hjb_consumption_scales_with_income(gamma, S):
    def household(S):
        m = dp.Model("ct")
        m.parameters(rho=0.05, gamma=gamma, r=0.03, w=S)
        m.exogenous("e", dp.Jump([0.2, 1.0], np.array([[-0.1, 0.1], [0.1, -0.1]])))
        m.state("a", S * np.linspace(0.0, 20.0, 60))
        m.control("c")
        m.drift("a", "r*a + w*e - c")
        m.reward("crra(c, gamma)")
        return m.solve()

    base, sol = household(1.0), household(S)
    assert sol.raw.converged
    np.testing.assert_allclose(sol.raw.c_policy / S, base.raw.c_policy, rtol=1e-6)


@pytest.mark.parametrize("S", [1e-4, 1e5])
@pytest.mark.parametrize("engine", ["collocation", "cubic", "schumaker", "fem"])
def test_projection_solvers_in_any_unit(engine, S):
    # Capital in units of S and productivity S^(1-alpha) describe one economy.
    from puremacro.vfi.collocation import solve_collocation
    from puremacro.vfi.fem import solve_fem
    from puremacro.vfi.splines import solve_spline_collocation

    alpha, delta, beta, sigma = 0.36, 0.1, 0.9, 4.0

    def next_capital(S):
        z, domain, x = S ** (1 - alpha), (1.5 * S, 6.0 * S), np.linspace(2.0, 5.0, 7) * S
        params = dict(alpha=alpha, delta=delta, sigma=sigma, z=z)
        if engine == "collocation":
            sol = solve_collocation(domain=[domain], orders=7, method="bellman", beta=beta, params=params)
            out = sol.basis.interpolate(sol.metadata["policy_coefficients"], x)
        elif engine == "fem":
            sol = solve_fem(domain, elements=15, method="bellman", beta=beta, params=dict(gamma=sigma),
                            return_fn=lambda k, kp: 0.0, transition_fn=lambda k: z * k**alpha + (1 - delta) * k)
            out = np.interp(x, sol.mesh.dim_nodes[0], sol.metadata["policy_values"])
        else:
            sol = solve_spline_collocation(domain=domain, n_knots=9, spline_type=engine, method="bellman",
                                           beta=beta, params=params)
            out = sol.basis.interpolate(sol.coefficients, x) if engine == "cubic" else sol.basis.eval(x)
        assert sol.converged
        return out / S

    np.testing.assert_allclose(next_capital(S), next_capital(1.0), rtol=1e-4)


def test_epstein_zin_and_entry_exit_values_scale_with_the_unit():
    # Both problems are homogeneous of degree one in the unit of account.
    from puremacro.vfi.epstein_zin import EpsteinZinProblem
    from puremacro.vfi.firm_dynamics import firm_value_with_exit

    grid = np.linspace(0.0, 5.0, 25)

    def ez(S):
        return EpsteinZinProblem(
            a_grid=S * grid, z_grid=np.array([0.5, 1.5]), P_z=np.array([[0.7, 0.3], [0.3, 0.7]]),
            return_fn=lambda ap, a, z, xp=np: np.where(1.02 * a + S * z - ap > 0, 1.02 * a + S * z - ap, -np.inf),
            beta=0.95, gamma=5.0, psi=1.5).solve()

    base, sol = ez(1.0), ez(1e-7)
    np.testing.assert_array_equal(sol.policy_aprime, base.policy_aprime)
    np.testing.assert_allclose(sol.V / 1e-7, base.V, rtol=1e-6)

    P, profit = np.array([[0.9, 0.1], [0.2, 0.8]]), np.array([-1.0, 1.0])
    # With exit in the low state: V_h = 1 + b*(0.2*V_l + 0.8*V_h), V_l = -1 + b*max(0, 0.9*V_l + 0.1*V_h).
    value, stay = firm_value_with_exit(1e-13 * profit, P, 0.9)
    ref, stay_ref = firm_value_with_exit(profit, P, 0.9)
    np.testing.assert_array_equal(stay, stay_ref)
    np.testing.assert_allclose(value / 1e-13, ref, rtol=1e-9)


@pytest.mark.parametrize("S", [1e-3, 30.0])
def test_the_terminal_check_of_a_transition_in_any_unit(S):
    # Capital in units of S and productivity S^(1-alpha) describe one economy, so a path
    # that converged at S = 1 has converged in every unit.
    from puremacro.dp.economy import load_economy

    text = (Path(dp.__file__).parent / "_examples" / "redistribution.mod").read_text(encoding="utf-8")
    text = (text.replace("nodes=240;", "nodes=60;").replace("    A=1;", f"    A={S ** (1 - .36)!r};")
            .replace("K=4.9;", f"K={4.9 * S!r};").replace("rebate=.06;", f"rebate={.06 * S!r};")
            .replace("amax*linspace", f"{S!r}*amax*linspace"))
    path = load_economy(text).solve()
    assert path.terminal_asset_gap / S == pytest.approx(8.1e-5, rel=1e-2)
    assert path.validate().passed
    # A gap of 1% of consumption per period is ten times the tolerance.
    missed = replace(path, terminal_asset_gap=0.01 * path.terminal.levels["C"])
    assert not missed.validate().passed
