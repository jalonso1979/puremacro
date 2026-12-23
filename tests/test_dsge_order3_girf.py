"""Generalized impulse responses of third-order pruned solutions.

    GIRF_h = E[y_h | u_0 = v, x_{-1}] - E[y_h | u_0 = 0, x_{-1}]

The expectation runs over the innovations that arrive after impact. Checked against
closed forms, against exact Gaussian quadrature over those innovations, and (slow)
against a Monte Carlo average.
"""
from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from puremacro.dsge import load_mod
from puremacro.dsge.pruning import Order3PrunedSolution

RHO, SD, LIN = 0.7, 0.05, 0.02
HORIZON = 8


def _solve(equations: str, variables: str, shocks: str, order: int = 3):
    names = variables.split()
    return load_mod(f"""
        var {variables}; varexo {' '.join(s.split(':')[0] for s in shocks.split())};
        model; {equations} end;
        initval; {' '.join(f'{n} = 0;' for n in names)} end;
        shocks; {' '.join('var {}; stderr {};'.format(*s.split(':')) for s in shocks.split())} end;
    """).solve(order=order)


@pytest.fixture(scope="module")
def static_cubic():
    """y = x^3 + lin x: the third-order solution is exact and there is no risk term."""
    return _solve(f"x = {RHO}*x(-1) + e; y = x^3 + {LIN}*x;", "x y", f"e:{SD}")


def _cubic_response(size: float, x0: float, sd: float) -> np.ndarray:
    """E[x_h^3 + lin x_h] given u_0 = size, minus the same given u_0 = 0.

    x_h is normal with mean rho^h (rho x0 + u_0) and variance sd^2 (1 - rho^{2h}) / (1 - rho^2),
    and E[X^3] = m^3 + 3 m v for X ~ N(m, v).
    """
    h = np.arange(HORIZON + 1)
    var = sd**2 * (1.0 - RHO ** (2 * h)) / (1.0 - RHO**2)
    hit, miss = RHO**h * (RHO * x0 + size), RHO**h * RHO * x0
    return hit**3 - miss**3 + (3.0 * var + LIN) * (hit - miss)


@pytest.mark.parametrize("size", [SD, -SD, 3 * SD])
@pytest.mark.parametrize("x0", [0.0, 0.08])
@pytest.mark.parametrize("sigma", [1.0, 0.5])
def test_response_of_a_cubic_matches_the_closed_form(static_cubic, size, x0, sigma):
    got = static_cubic.girf("e", size=size, horizon=HORIZON, x0=np.array([x0]), sigma=sigma)
    np.testing.assert_allclose(got["y"], _cubic_response(size, x0, sigma * SD), rtol=1e-11)
    np.testing.assert_allclose(got["x"], size * RHO ** np.arange(HORIZON + 1), rtol=1e-12)


def test_every_entry_point_reports_the_same_response(static_cubic):
    want = _cubic_response(SD, 0.0, SD)
    np.testing.assert_allclose(static_cubic.irf("e", horizon=HORIZON, size=SD)["y"], want, rtol=1e-11)
    report = static_cubic.stoch_simul(irf=HORIZON)
    np.testing.assert_allclose(report.irfs["y_e"], want, rtol=1e-11)


def test_response_of_a_discounted_cubic_claim():
    """y = beta E y(+1) + x^3 has the exact solution y = A x^3 + C x.

    From E[x'^3] = rho^3 x^3 + 3 rho s^2 x: A = 1 / (1 - beta rho^3) and
    C = 3 beta rho s^2 A / (1 - beta rho).
    """
    beta = 0.95
    sol = _solve(f"x = {RHO}*x(-1) + e; y = {beta}*y(+1) + x^3;", "x y", f"e:{SD}")
    a = 1.0 / (1.0 - beta * RHO**3)
    c = 3.0 * beta * RHO * SD**2 * a / (1.0 - beta * RHO)
    h = np.arange(HORIZON + 1)
    var = SD**2 * (1.0 - RHO ** (2 * h)) / (1.0 - RHO**2)
    mean = SD * RHO**h
    want = a * (mean**3 + 3.0 * mean * var) + c * mean
    np.testing.assert_allclose(sol.girf("e", size=SD, horizon=HORIZON)["y"], want, rtol=1e-11)
    # Without the later innovations the response is A mean^3 + C mean, about half as large.
    zero = sol.girf("e", size=SD, horizon=HORIZON, future_shocks="zero")["y"]
    np.testing.assert_allclose(zero, a * mean**3 + c * mean, rtol=1e-11)
    assert zero.iloc[-1] < 0.6 * want[-1]


@pytest.fixture(scope="module")
def two_state():
    """Two nonlinear states, correlated innovations and a forward-looking price."""
    return load_mod("""
        var a b p; varexo e w;
        model;
          a = 0.8*a(-1) + 0.3*b(-1)^2 + 0.2*a(-1)*b(-1) + e + 0.4*e*b(-1) + 0.5*w^2 + a(-1)^2*w;
          b = 0.5*b(-1) - 0.2*a(-1) + 0.6*a(-1)^2 + w + 0.3*b(-1)^3;
          p = 0.9*p(+1) + a*b + a^2 + b^3 + 0.5*b;
        end;
        initval; a = 0; b = 0; p = 0; end;
        shocks; var e; stderr 0.1; var w; stderr 0.2; corr e, w = 0.4; end;
    """).solve(order=3)


def _expectation_by_quadrature(sol, impulse, x0, horizon: int, sigma: float) -> np.ndarray:
    """E over later innovations of the path difference, by tensor Gauss-Hermite quadrature.

    The pruned path is a polynomial of degree three in those innovations, and three nodes
    per dimension integrate polynomials of degree five exactly.
    """
    nodes, weights = np.array([-np.sqrt(3.0), 0.0, np.sqrt(3.0)]), np.array([1.0, 4.0, 1.0]) / 6.0
    chol = np.linalg.cholesky(sigma**2 * sol.shock_cov)
    n_e = sol.n_shocks
    total = 0.0
    for pick in product(range(3), repeat=horizon * n_e):
        draws = np.vstack([np.zeros(n_e), nodes[list(pick)].reshape(horizon, n_e) @ chol.T])
        paths = []
        for hit in (np.asarray(impulse), np.zeros(n_e)):
            draws[0] = hit
            parts = sol._pruned_path(draws, sigma, x0=x0)
            paths.append(np.hstack([sum(parts[:3]), sum(parts[3:])]))
        total = total + np.prod(weights[list(pick)]) * (paths[0] - paths[1])
    return total


@pytest.mark.parametrize("x0", [None, np.array([0.15, -0.3])])
@pytest.mark.parametrize("sigma", [1.0, 1.7])
def test_response_of_a_two_state_model_matches_exact_quadrature(two_state, x0, sigma):
    horizon = 3
    for name, impulse in (("e", [0.2, 0.0]), ("w", [0.0, -0.3])):
        got = two_state.girf(name, size=max(impulse, key=abs), horizon=horizon, x0=x0, sigma=sigma)
        want = _expectation_by_quadrature(two_state, impulse, x0, horizon, sigma)
        np.testing.assert_allclose(got.to_numpy(), want, rtol=1e-10, atol=1e-14)
        # The later innovations matter here: dropping them is a different number.
        zero = two_state.girf(name, size=max(impulse, key=abs), horizon=horizon, x0=x0,
                              sigma=sigma, future_shocks="zero")
        assert np.max(np.abs(zero["p"] - want[:, 2])[1:]) > 1e-3


@pytest.mark.slow
def test_response_of_a_two_state_model_matches_a_large_simulation(two_state):
    """Monte Carlo over 400,000 futures with a vectorised pruned recursion written here."""
    sol, horizon, n = two_state, 12, 400_000
    rng = np.random.default_rng(11)
    future = rng.multivariate_normal(np.zeros(2), sol.shock_cov, size=(horizon, n), method="cholesky")
    c = {k: np.vstack([getattr(sol, "H_" + k), getattr(sol, "G_" + k)]) for k in
         ("xx", "xu", "uu", "xxx", "xxu", "xuu", "uuu", "x_sigmasigma", "u_sigmasigma")}
    gx, gu = np.vstack([sol.G, sol.F]), np.vstack([sol.N, sol.L])
    gss = np.concatenate([sol.H_sigmasigma, sol.G_sigmasigma])

    def kron(*factors):
        out = factors[0]
        for f in factors[1:]:
            out = np.einsum("ni,nj->nij", out, f).reshape(len(out), -1)
        return out

    def run(first):
        x1 = x2 = x3 = np.zeros((n, 2))
        out = []
        for t in range(horizon + 1):
            u = np.broadcast_to(first, (n, 2)) if t == 0 else future[t - 1]
            v1 = x1 @ gx.T + u @ gu.T
            v2 = (x2 @ gx.T + 0.5 * kron(x1, x1) @ c["xx"].T + kron(x1, u) @ c["xu"].T
                  + 0.5 * kron(u, u) @ c["uu"].T + 0.5 * gss)
            v3 = (x3 @ gx.T + kron(x1, x2) @ c["xx"].T + kron(x2, u) @ c["xu"].T
                  + kron(x1, x1, x1) @ c["xxx"].T / 6 + 0.5 * kron(x1, x1, u) @ c["xxu"].T
                  + 0.5 * kron(x1, u, u) @ c["xuu"].T + kron(u, u, u) @ c["uuu"].T / 6
                  + 0.5 * x1 @ c["x_sigmasigma"].T + 0.5 * u @ c["u_sigmasigma"].T)
            out.append(v1 + v2 + v3)
            x1, x2, x3 = v1[:, :2], v2[:, :2], v3[:, :2]
        return np.array(out)

    gap = run(np.array([0.2, 0.0])) - run(np.zeros(2))
    mean, error = gap.mean(axis=1), gap.std(axis=1) / np.sqrt(n)
    got = sol.girf("e", size=0.2, horizon=horizon).to_numpy()
    assert np.all(np.abs(got - mean) <= 5.0 * error + 1e-10)   # sampling error is zero at impact
    zero = sol.girf("e", size=0.2, horizon=horizon, future_shocks="zero").to_numpy()
    assert np.max(np.abs(zero - mean) / (error + 1e-10)) > 50.0


def test_zero_future_shocks_is_the_difference_of_two_simulated_paths(two_state):
    """The computation of releases up to 7.1.1 stays available under an explicit name."""
    shocks = np.zeros((HORIZON + 1, 2))
    base = two_state.simulate(periods=HORIZON + 1, shocks=shocks, burn=0).to_frame()
    shocks[0, 0] = 0.2
    hit = two_state.simulate(periods=HORIZON + 1, shocks=shocks, burn=0).to_frame()
    got = two_state.irf("e", size=0.2, horizon=HORIZON, future_shocks="zero")
    np.testing.assert_allclose(got.to_numpy(), (hit - base)[got.columns].to_numpy(), atol=1e-14)
    with pytest.raises(ValueError, match="'integrate' or 'zero'"):
        two_state.girf("e", future_shocks="none")


def test_without_risk_the_two_definitions_agree(two_state):
    a = two_state.girf("w", size=0.2, horizon=HORIZON, sigma=0.0)
    b = two_state.girf("w", size=0.2, horizon=HORIZON, sigma=0.0, future_shocks="zero")
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), atol=1e-14)


def test_a_solution_without_states_responds_on_impact_only():
    """``y = u + u^2 + u^3``: 0.5 guu = 1 and guuu / 6 = 1."""
    empty = dict(G=np.zeros((0, 0)), N=np.zeros((0, 1)), F=np.zeros((1, 0)))
    sol = Order3PrunedSolution(
        L=np.ones((1, 1)), G_uu=np.full((1, 1), 2.0), G_uuu=np.full((1, 1), 6.0),
        control_names=("y",), shock_names=("e",), **empty,
    )
    got = sol.girf("e", size=0.5, horizon=2)["y"]
    np.testing.assert_allclose(got, [0.5 + 0.25 + 0.125, 0.0, 0.0], atol=1e-15)


def test_unknown_keywords_are_named(static_cubic):
    """``shock_size=2`` used to be dropped in silence and the response had size one."""
    with pytest.warns(UserWarning, match=r"\['shock_size'\] are ignored"):
        static_cubic.girf("e", shock_size=2.0)
