"""Mazo A4: choque puro de incertidumbre en el RBC con inversión irreversible.

RBC con trabajo endógeno, piso de inversión bruta i >= 0 y volatilidad estocástica
de la PTF:
    a' = rho_a a - exp(2v)/2 + exp(v) eps',   v' = (1 - rho_v) vbar + rho_v v + tau_v u'.
El término -exp(2v)/2 conserva E[A'] en niveles. A igual capital y PTF se compara
v0 = vbar con v0 = vbar + log 2 (la desviación estándar pasa de .02 a .04). El
Bellman lo resuelve ``puremacro.vfi.Case2Problem`` en una malla de capital que impone
i >= 0; la política continua sale de la derivada local de la función de valor. Imprime
los cuadros de las láminas «Un choque puro de incertidumbre antes de que cambie la
PTF» y «Qué añade la realización de la productividad en el siguiente trimestre», y
dibuja ``graphs/nb/fig_rbc_incertidumbre_estocastica.pdf`` (GIRF con 2,048 pares
antitéticos). Es la sección 9 del cuaderno T02_D, archivado el 1-dic-2026; el mismo
modelo sin el piso está en ``scripts/riesgo_reversible_a5.py``.

Tarda unos 8 minutos y llega a ~6 GB de memoria (malla fina de 1,754 nodos de capital
por 81 x 17 estados exógenos).

Uso desde la raíz del repositorio:
    python3 -m scripts.riesgo_irreversible_a4
    python3 -m scripts.figuras_en scripts.riesgo_irreversible_a4
"""

from __future__ import annotations

from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.polynomial.hermite import hermgauss
from puremacro.vfi import Case2Problem
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import savgol_filter
from scipy.sparse import coo_matrix

from figuras_curso import LAMINA, NOTA, S1, S2, guardar, setup_style

# Calibración del RBC trimestral (T02_D §8): log-consumo, ocio con nu = 1.5, l̄ = .33.
rbc_p = dict(alpha=0.33, beta=0.99, delta=0.025, sigma=1.0, nu=1.5, lbar=0.33, rho=0.95)
rbc_p["rbar"] = 1 / rbc_p["beta"] - 1 + rbc_p["delta"]
rbc_p["yk"] = rbc_p["rbar"] / rbc_p["alpha"]
rbc_p["ck"] = rbc_p["yk"] - rbc_p["delta"]
rbc_kbar = rbc_p["lbar"] * (rbc_p["alpha"] / rbc_p["rbar"])**(1 / (1 - rbc_p["alpha"]))
rbc_cbar = rbc_p["ck"] * rbc_kbar
rbc_mu = ((1 - rbc_p["alpha"]) * rbc_p["yk"] * rbc_kbar / rbc_p["lbar"]
          * rbc_cbar**(-rbc_p["sigma"]) * (1 - rbc_p["lbar"])**rbc_p["nu"])

# Volatilidad estocástica: mediana .02, rho_v = .8, tau_v = .15 (didáctica, no estimada).
sv_params = dict(rbc_p, mu=rbc_mu, rho_v=.8, tau_v=.15, vbar=np.log(.02))
sv_ybar = rbc_p["yk"] * rbc_kbar
sv_jump = np.log(2)


def momentos_ptf():
    """Media y varianza de A_1 dado a_0 = 0, integrando la lognormal (Gauss–Hermite)."""
    z, w = hermgauss(9)
    z, w = np.sqrt(2) * z, w / np.sqrt(np.pi)
    filas = []
    for sd in [.02, .04]:
        future_A = np.exp(-.5 * sd**2 + sd * z)
        mean_A = w @ future_A
        variance_A = w @ (future_A - mean_A)**2
        np.testing.assert_allclose(mean_A, 1., atol=1e-13)
        np.testing.assert_allclose(variance_A, np.expm1(sd**2), rtol=1e-10)
        filas.append([sd, mean_A, variance_A])
    return pd.DataFrame(filas, columns=["DE innovación log-PTF", "E[A1 | a0=0]", "Var[A1 | a0=0]"])


def sv_weights(grid, x):
    """Linear interpolation; constant extension at the finite grid boundary."""
    index = np.clip(np.searchsorted(grid, x) - 1, 0, len(grid) - 2)
    weight = np.clip((x - grid[index]) / (grid[index + 1] - grid[index]), 0, 1)
    return index, weight


def sv_transition(ag, vg, p, nq):
    """Sparse quadrature/interpolation operator for (a', v') given (a, v)."""
    nodes, weights = hermgauss(nq)
    nodes, weights = np.sqrt(2) * nodes, weights / np.sqrt(np.pi)
    a, v = np.meshgrid(ag, vg, indexing="ij")
    a, v = a.ravel()[:, None, None], v.ravel()[:, None, None]
    ap = p["rho"] * a - .5 * np.exp(2 * v) + np.exp(v) * nodes[None, :, None]
    vp = (1 - p["rho_v"]) * p["vbar"] + p["rho_v"] * v + p["tau_v"] * nodes[None, None, :]
    ap, vp = np.broadcast_arrays(ap, vp)
    ia, wa = sv_weights(ag, ap)
    iv, wv = sv_weights(vg, vp)
    probability = np.broadcast_to(weights[None, :, None] * weights[None, None, :], ap.shape)
    row = np.broadcast_to(np.arange(len(ag) * len(vg))[:, None, None], ap.shape)
    rows, columns, values = [], [], []
    for da in (0, 1):
        for dv in (0, 1):
            rows.append(row.ravel())
            columns.append(((ia + da) * len(vg) + iv + dv).ravel())
            values.append((probability * (wa if da else 1 - wa) * (wv if dv else 1 - wv)).ravel())
    size = len(ag) * len(vg)
    return coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
                      shape=(size, size)).tocsr()


def sv_allocation(labor, capital, log_tfp, p):
    """Intratemporal FOC gives c(l); resources then give k'(l)."""
    output = np.exp(log_tfp) * capital**p["alpha"] * labor**(1 - p["alpha"])
    consumption = ((1 - p["alpha"]) * output / labor * (1 - labor)**p["nu"] / p["mu"])**(1 / p["sigma"])
    next_capital = output + (1 - p["delta"]) * capital - consumption
    return consumption, output, next_capital


def sv_floor_labor(k, a, p):
    """Find labor at i=0, without taking logarithms of investment."""
    lower, upper = np.full_like(k, 1e-6), np.full_like(k, 1 - 1e-6)
    for _ in range(45):
        mid = (lower + upper) / 2
        _, _, kp = sv_allocation(mid, k, a, p)
        below = kp < (1 - p["delta"]) * k
        lower, upper = np.where(below, mid, lower), np.where(below, upper, mid)
    return (lower + upper) / 2


def sv_static_given_i(k, a, investment, p):
    """Static labor optimum conditional on investment; safeguarded Newton."""
    k, a, investment = np.broadcast_arrays(k, a, investment)
    lower = np.full_like(k, 1e-8)
    upper = np.full_like(k, 1 - 1e-9)
    labor = np.full_like(k, p['lbar'])
    feasible = investment < np.exp(a) * k**p['alpha'] * (1 - 1e-9)**(1 - p['alpha'])
    target = np.where(feasible, np.maximum(investment, 0), 0)
    for _ in range(40):
        c, y, _ = sv_allocation(labor, k, a, p)
        residual = y - c - target
        if np.max(np.abs(residual)) < 1e-12:
            break
        lower = np.where(residual < 0, labor, lower)
        upper = np.where(residual >= 0, labor, upper)
        derivative = (1 - p['alpha']) * y / labor + c * (p['alpha'] / labor + p['nu'] / (1 - labor)) / p['sigma']
        new = labor - residual / derivative
        new = np.where((new > lower) & (new < upper), new, (lower + upper) / 2)
        labor = np.where(np.abs(residual) < 1e-12, labor, new)
    c, y, _ = sv_allocation(labor, k, a, p)
    assert np.max(np.abs((y - c - target)[feasible])) < 1e-9, np.max(np.abs((y - c - target)[feasible]))
    return c, y, labor, feasible


def sv_utility(c, l, p):
    consumption = np.log(c) if p['sigma'] == 1 else np.expm1((1 - p['sigma']) * np.log(c)) / (1 - p['sigma'])
    leisure = np.log1p(-l) if p['nu'] == 1 else np.expm1((1 - p['nu']) * np.log1p(-l)) / (1 - p['nu'])
    return consumption + p['mu'] * leisure


def sv_solve(p, M=8, na=51, nv=9, nq=5, span=.6, kbounds=(.45, 1.8), initial=None, radius=8, window=15):
    """Bellman on a geometric capital grid: retreating M nodes is exactly k' = (1 - delta) k."""
    start = perf_counter()
    step = -np.log1p(-p['delta']) / M
    kbar = p['lbar'] * (p['alpha'] / (1 / p['beta'] - 1 + p['delta']))**(1 / (1 - p['alpha']))
    kg = kbar * np.exp(step * np.arange(int(np.floor(np.log(kbounds[0]) / step)),
                                        int(np.ceil(np.log(kbounds[1]) / step)) + 1))
    ag = np.linspace(-span, span, na)
    vg = p['vbar'] + np.linspace(-2, 2, nv) * np.log(2)
    nk = len(kg)
    nz = na * nv
    shape = (nk, na, nv)
    P = sv_transition(ag, vg, p, nq)
    if initial is None:
        # This upper bound includes every resource-feasible grid choice: l<1, c>0.
        max_growth = 1 - p['delta'] + np.exp(span) * kg[0]**(p['alpha'] - 1)
        max_shift = int(np.ceil(np.log(max_growth) / step))
        actions = np.arange(-M, max_shift + 1)
        indices = np.arange(nk)[None, :, None] + actions[:, None, None]
        indices = np.broadcast_to(indices, (len(actions), nk, nz)).copy()
    else:
        k, a, v = np.meshgrid(kg, ag, vg, indexing='ij')
        old = RegularGridInterpolator((initial['kg'], initial['ag'], initial['vg']), np.log(initial['policy_kp']),
                                      bounds_error=False, fill_value=None)
        logkp = old(np.stack([k, a, v], axis=-1))
        centers = np.rint((logkp - np.log(kg[0])) / step).astype(int).reshape(nk, nz)
        offsets = np.arange(-radius, radius + 1)
        indices = np.concatenate([centers[None, :, :] + offsets[:, None, None],
                                  np.broadcast_to(np.maximum(np.arange(nk) - M, 0)[None, :, None], (1, nk, nz))])
        actions = np.arange(len(indices))
    valid = (indices >= 0) & (indices < nk) & (indices >= np.arange(nk)[None, :, None] - M)
    indices = np.clip(indices, 0, nk - 1)
    # Small batches keep static labor optimization from allocating multi-GB temporaries.
    reward = np.empty(indices.shape, dtype=float)
    for batch_start in range(0, len(actions), 2):
        batch_stop = min(batch_start + 2, len(actions))
        if initial is None:
            kp = kg[indices[batch_start:batch_stop, :, 0]][:, :, None]
            investment = kp - (1 - p['delta']) * kg[None, :, None]
            c, y, l, feasible = sv_static_given_i(kg[None, :, None], ag[None, None, :], investment, p)
            payoff = sv_utility(c, l, p)
            payoff = np.repeat(payoff[:, :, :, None], nv, axis=3).reshape(batch_stop - batch_start, nk, nz)
            feasible = np.repeat(feasible[:, :, :, None], nv, axis=3).reshape(batch_stop - batch_start, nk, nz)
        else:
            investment = kg[indices[batch_start:batch_stop]] - (1 - p['delta']) * kg[None, :, None]
            c, y, l, feasible = sv_static_given_i(kg[None, :, None], np.repeat(ag, nv)[None, None, :], investment, p)
            payoff = sv_utility(c, l, p)
        reward[batch_start:batch_stop] = np.where(valid[batch_start:batch_stop] & feasible, payoff, -np.inf)
    if not np.isfinite(reward).any(axis=0).all():
        raise ValueError("Some states have no feasible action; revise the grid domain or action search")
    del c, y, l, feasible, investment, valid, payoff

    # The dynamic fixed point is solved by puremacro.
    def return_fn(d, k, z, xp=np):
        return reward

    def aprime_fn(di, ki, zi):
        return indices

    problem = Case2Problem(a_grid=kg, z_grid=np.arange(nz), P_z=P.toarray(), d_grid=actions,
                           return_fn=return_fn, aprime_fn=aprime_fn, beta=p['beta'],
                           options={'tol': 1e-8, 'n_howard': 30})
    result = problem.solve()
    aa = np.arange(nk)[:, None]
    zz = np.arange(nz)[None, :]
    policy_indices = indices[result.policy_d, aa, zz]
    policy_kp = kg[policy_indices].reshape(shape)
    if initial is not None:
        interior = (aa > 2 * M) & (aa < nk - 2 * M)
        edge = interior & np.isin(result.policy_d, [0, 2 * radius]) & (policy_indices > aa - M) & (policy_indices < nk - 1)
        # An interior endpoint would invalidate the restricted action search.
        assert not edge.any(), 'Expand the policy-search window'
    # Exact Bellman residual over the declared action set, evaluated after Howard steps.
    EV = result.V @ P.toarray().T
    bellman = np.full_like(result.V, -np.inf)
    for action in range(len(actions)):
        bellman = np.maximum(bellman, reward[action] + p['beta'] * EV[indices[action], zz])
    bellman_error = float(np.max(np.abs(bellman - result.V)))
    assert bellman_error < 1e-8
    # Local cubic differentiation of the native value function on the log-k grid.
    marginal = savgol_filter(result.V, window, 3, deriv=1, delta=step, axis=0) / kg[:, None]
    assert marginal.min() > 0
    expected = p['beta'] * (P @ marginal.T).T.reshape(shape)
    sol = dict(kg=kg, ag=ag, vg=vg, p=p.copy(), marginal=marginal.reshape(shape), expected=expected,
               interpolator=RegularGridInterpolator((kg, ag, vg), expected, bounds_error=False, fill_value=None),
               iterations=result.n_iter, error=bellman_error, seconds=perf_counter() - start, quadrature=nq,
               native=result, policy_kp=policy_kp, step=step, window=window)
    return sol


def sv_choose(solution, capital, log_tfp, log_sd):
    """Re-solve the intratemporal/KKT conditions at any supplied current state."""
    p = solution["p"]
    k, a, v = np.broadcast_arrays(capital, log_tfp, log_sd)
    shape = k.shape
    k, a, v = k.ravel(), a.ravel(), v.ravel()

    def expected_at(kp):
        points = np.column_stack([np.clip(kp, solution["kg"][0], solution["kg"][-1]),
                                  np.clip(a, solution["ag"][0], solution["ag"][-1]),
                                  np.clip(v, solution["vg"][0], solution["vg"][-1])])
        return solution["interpolator"](points)

    lower = sv_floor_labor(k, a, p)
    upper = np.full_like(k, 1 - 1e-6)
    for _ in range(40):
        labor = (lower + upper) / 2
        c, y, kp = sv_allocation(labor, k, a, p)
        residual = c**(-p["sigma"]) - expected_at(kp)
        lower = np.where(residual < 0, labor, lower)
        upper = np.where(residual >= 0, labor, upper)
    labor = (lower + upper) / 2
    c, y, kp = sv_allocation(labor, k, a, p)
    lam = c**(-p["sigma"])
    eta = np.maximum(lam - expected_at(kp), 0)
    outside = ((k < solution["kg"][0]) | (kp < solution["kg"][0]) |
               (k > solution["kg"][-1]) | (kp > solution["kg"][-1]) |
               (a < solution["ag"][0]) | (a > solution["ag"][-1]) |
               (v < solution["vg"][0]) | (v > solution["vg"][-1]))
    return {name: value.reshape(shape) for name, value in
            dict(kp=kp, c=c, y=y, l=labor, i=kp - (1 - p["delta"]) * k,
                 lam=lam, eta=eta, outside=outside).items()}


def sv_audit(solution, states, nq=9):
    """Euler residual with fresh quadrature and future choices, not the cached RHS."""
    p = solution["p"]
    k, a, v = np.asarray(states).T
    now = sv_choose(solution, k, a, v)
    nodes, weights = hermgauss(nq)
    nodes, weights = np.sqrt(2) * nodes, weights / np.sqrt(np.pi)
    ap = p["rho"] * a[:, None, None] - .5 * np.exp(2 * v[:, None, None]) + np.exp(v[:, None, None]) * nodes[None, :, None]
    vp = (1 - p["rho_v"]) * p["vbar"] + p["rho_v"] * v[:, None, None] + p["tau_v"] * nodes[None, None, :]
    kn, ap, vp = np.broadcast_arrays(now["kp"][:, None, None], ap, vp)
    future = sv_choose(solution, kn, ap, vp)
    marginal = (future["lam"] * (p["alpha"] * future["y"] / kn + 1 - p["delta"])
                - (1 - p["delta"]) * future["eta"])
    rhs = p["beta"] * np.sum(marginal * weights[None, :, None] * weights[None, None, :], axis=(1, 2))
    euler = (now["lam"] - now["eta"] - rhs) / now["lam"]
    intratemporal = (p["mu"] * (1 - now["l"])**(-p["nu"])
                     / (now["lam"] * (1 - p["alpha"]) * now["y"] / now["l"]) - 1)
    return dict(euler_max=float(np.max(np.abs(euler))),
                euler_p95=float(np.quantile(np.abs(euler), .95)),
                resources=float(np.max(np.abs(now["c"] + now["i"] - now["y"]))),
                labor=float(np.max(np.abs(intratemporal))),
                complementarity=float(np.max(np.abs(now["i"] * now["eta"]))),
                min_i=float(now["i"].min()), min_c=float(now["c"].min()),
                min_eta=float(now["eta"].min()), binding=int((now["eta"] > 1e-8).sum()),
                outside=int(now["outside"].sum() + future["outside"].sum()))


def sv_impact(solution, a0, shock=np.log(2)):
    """Riesgo alto menos riesgo base en t = 0: c en % de c̄; i, y en % de ȳ; l en % de l̄."""
    low = sv_choose(solution, rbc_kbar, a0, solution["p"]["vbar"])
    high = sv_choose(solution, rbc_kbar, a0, solution["p"]["vbar"] + shock)
    return np.array([100 * (high["c"] - low["c"]) / rbc_cbar,
                     100 * (high["i"] - low["i"]) / sv_ybar,
                     100 * (high["y"] - low["y"]) / sv_ybar,
                     100 * (high["l"] - low["l"]) / rbc_p["lbar"]], dtype=float)


def sv_girf(solution, a0=0., pairs=2048, horizon=24, shock=np.log(2), seed=8401):
    """Paired conditional GIRF; SE clusters each antithetic pair together."""
    p = solution["p"]
    rng = np.random.default_rng(seed)
    innovations = rng.normal(size=(horizon - 1, pairs, 2))
    innovations = np.concatenate([innovations, -innovations], axis=1)
    k = np.full((2, 2 * pairs), rbc_kbar)
    a = np.full_like(k, a0)
    v = np.full_like(k, p["vbar"])
    v[1] += shock
    means, errors, binding_rates = [], [], []
    outside = 0
    for t in range(horizon):
        chosen = sv_choose(solution, k, a, v)
        outside += int(chosen["outside"].sum())
        binding = (chosen["i"] < 1e-8).astype(float)
        values = np.stack([chosen["c"] / rbc_cbar, chosen["i"] / sv_ybar,
                           chosen["y"] / sv_ybar, chosen["l"] / rbc_p["lbar"], binding], axis=-1)
        difference = 100 * (values[1] - values[0])
        clusters = .5 * (difference[:pairs] + difference[pairs:])
        means.append(clusters.mean(axis=0))
        errors.append(clusters.std(axis=0, ddof=1) / np.sqrt(pairs))
        binding_rates.append(100 * binding.mean(axis=1))
        if t < horizon - 1:
            a = p["rho"] * a - .5 * np.exp(2 * v) + np.exp(v) * innovations[t, :, 0]
            v = (1 - p["rho_v"]) * p["vbar"] + p["rho_v"] * v + p["tau_v"] * innovations[t, :, 1]
            k = chosen["kp"]
    return dict(mean=np.asarray(means), se=np.asarray(errors),
                binding=np.asarray(binding_rates), outside=outside, pairs=pairs)


def sv_bellman_spotcheck(solution, count=40, seed=8321):
    """Compare native values against all next-capital nodes at selected states."""
    p = solution["p"]
    kg, ag, vg = solution["kg"], solution["ag"], solution["vg"]
    rng = np.random.default_rng(seed)
    ki = rng.integers(0, len(kg), count)
    zi = rng.integers(0, len(ag) * len(vg), count)
    # Include domain corners and the central state, not only random interior states.
    edge_z = np.array([ia * len(vg) + iv for ia in [0, len(ag) // 2, len(ag) - 1]
                       for iv in [0, len(vg) // 2, len(vg) - 1]])
    ki = np.r_[ki, np.repeat([0, len(kg) // 2, len(kg) - 1], len(edge_z))]
    zi = np.r_[zi, np.tile(edge_z, 3)]
    k = kg[ki][None, :]
    a = ag[zi // len(vg)][None, :]
    investment = kg[:, None] - (1 - p["delta"]) * k
    c, y, l, feasible = sv_static_given_i(k, a, investment, p)
    reward = np.where(feasible & (investment >= -1e-12), sv_utility(c, l, p), -np.inf)
    P = sv_transition(ag, vg, p, solution["quadrature"])
    EV = (P @ solution["native"].V.T).T
    full = (reward + p["beta"] * EV[:, zi]).max(axis=0)
    return float(np.max(np.abs(full - solution["native"].V[ki, zi])))


def sv_redifferentiate(solution, window):
    """Sensitivity check using the same puremacro value solution."""
    changed = solution.copy()
    marginal = savgol_filter(solution["native"].V, window, 3, deriv=1,
                             delta=solution["step"], axis=0) / solution["kg"][:, None]
    P = sv_transition(solution["ag"], solution["vg"], solution["p"], solution["quadrature"])
    expected = solution["p"]["beta"] * (P @ marginal.T).T.reshape(solution["expected"].shape)
    changed["interpolator"] = RegularGridInterpolator((solution["kg"], solution["ag"], solution["vg"]),
                                                      expected, bounds_error=False, fill_value=None)
    return changed


def resolver():
    """Malla semilla, inicial (M=16) y refinada (M=32, 81 x 17, cuadratura 7 x 7), con auditorías."""
    sv_seed = sv_solve(sv_params, M=8)
    sv_coarse = sv_solve(sv_params, M=16, initial=sv_seed)
    sv_fine = sv_solve(sv_params, M=32, na=81, nv=17, nq=7, initial=sv_coarse)
    rng = np.random.default_rng(8201)
    states = np.column_stack([rbc_kbar * rng.uniform(.8, 1.2, 100),
                              rng.uniform(-.32, .08, 100),
                              sv_params["vbar"] + rng.uniform(0, sv_jump, 100)])
    states = np.vstack([states, [[rbc_kbar, a, sv_params["vbar"] + v]
                                 for a in [0, -.25, -.30] for v in [0, sv_jump]]])
    audits = [sv_audit(s, states) for s in [sv_coarse, sv_fine]]
    diagnostico = pd.DataFrame(
        [[s["iterations"], s["error"], au["euler_max"], au["binding"], s["seconds"], len(s["kg"])]
         for s, au in zip([sv_coarse, sv_fine], audits)],
        index=["Inicial", "Refinada"],
        columns=["Iteraciones", "Residuo de Bellman", "Máx. residuo Euler relativo",
                 "Estados con i=0", "Segundos", "Nodos de capital"]).T
    # Numerical checks cover active and inactive constraints, not a preferred economic sign.
    for au in audits:
        assert au["min_c"] > 0 and au["min_i"] > -1e-9 and au["min_eta"] >= 0
        assert au["resources"] < 1e-10 and au["labor"] < 1e-10
        assert au["complementarity"] < 1e-9
        assert 0 < au["binding"] < len(states) and au["outside"] == 0
    assert audits[1]["euler_max"] < 1e-4, audits[1]
    refinamiento = max(np.max(np.abs(sv_impact(sv_fine, a) - sv_impact(sv_coarse, a))) for a in [0., -.25])
    assert refinamiento < .02, refinamiento  # puntos porcentuales
    np.testing.assert_array_equal(sv_impact(sv_fine, 0., shock=0.), np.zeros(4))
    huecos = [sv_bellman_spotcheck(s) for s in [sv_coarse, sv_fine]]
    assert max(huecos) < 1e-7, huecos
    suave = sv_redifferentiate(sv_fine, 21)
    suavizado = max(np.max(np.abs(sv_impact(suave, a) - sv_impact(sv_fine, a))) for a in [0., -.25])
    assert suavizado < .02, suavizado
    impactos = pd.DataFrame([[nombre, a0, *sv_impact(s, a0)]
                             for nombre, s in zip(["Inicial", "Refinada"], [sv_coarse, sv_fine])
                             for a0 in [0., -.25]],
                            columns=["Malla", "a0", "dc0/cbar (pp)", "di0/ybar (pp)",
                                     "dy0/ybar (pp)", "dl0/lbar (pp)"])
    controles = dict(refinamiento_pp=refinamiento, bellman_todas_las_acciones=huecos,
                     ventana_derivada_pp=suavizado)
    return sv_fine, diagnostico, impactos, controles


def girfs(sv_fine):
    """GIRF por pares desde (k̄, 0) y (k̄, -.25); el cero exacto bajo choque nulo."""
    respuestas = {a0: sv_girf(sv_fine, a0=a0) for a0 in [0., -.25]}
    filas, piso = [], []
    for a0, r in respuestas.items():
        assert r["outside"] == 0, "Expand the state grid before interpreting this simulation"
        np.testing.assert_allclose(r["mean"][0, :4], sv_impact(sv_fine, a0), atol=1e-10)
        for h in [0, 1, 4, 12, 23]:
            filas.append([a0, h, r["mean"][h, 0], r["se"][h, 0], r["mean"][h, 1], r["se"][h, 1]])
            piso.append([a0, h, *r["binding"][h], r["mean"][h, 4], r["se"][h, 4]])
    cero = sv_girf(sv_fine, pairs=8, horizon=5, shock=0.)
    np.testing.assert_array_equal(cero["mean"], np.zeros_like(cero["mean"]))
    np.testing.assert_array_equal(cero["se"], np.zeros_like(cero["se"]))
    tabla = pd.DataFrame(filas, columns=["a0", "h", "dc/cbar (pp)", "error MC c",
                                         "di/ybar (pp)", "error MC i"])
    tabla_piso = pd.DataFrame(piso, columns=["a0", "h", "P0 (%)", "P1 (%)", "dP (pp)", "error MC (pp)"])
    return respuestas, tabla, tabla_piso


def comprobar_laminas(momentos, impactos, respuestas):
    """Las cifras que el Mazo 4 escribe con letra (láminas 59–61), a media unidad de su última cifra."""
    def cerca(x, y, tol):
        assert abs(x - y) <= tol, (x, y)

    cerca(momentos.iloc[0, 2], .000400, 5e-7)
    cerca(momentos.iloc[1, 2], .001601, 5e-7)
    fina = impactos[impactos["Malla"] == "Refinada"].set_index("a0")
    for valor, lamina in zip(fina.loc[0.].iloc[1:], [-.068, .095, .043, .064]):
        cerca(valor, lamina, 5e-4)
    base, deprimida = respuestas[0.], respuestas[-.25]
    for r, dc, di, p0, p1 in ((base, -.051, .081, 0.0, 0.0), (deprimida, -.265, .358, 4.7, 20.7)):
        cerca(r["mean"][1, 0], dc, 5e-4)
        cerca(r["mean"][1, 1], di, 5e-4)
        cerca(r["binding"][1, 0], p0, .05)
        cerca(r["binding"][1, 1], p1, .05)
    cerca(base["mean"][4, 0], -.016, 5e-4)
    cerca(base["mean"][4, 1], .075, 5e-4)
    assert base["pairs"] == deprimida["pairs"] == 2048


def figura(respuestas):
    """Diferencias medias entre riesgo alto y base, con bandas de ±1.96 errores Monte Carlo."""
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=LAMINA["completa"], layout="constrained")
    t = np.arange(24)
    for a0, etiqueta, estilo in zip([0., -.25], ["a₀ = 0", "a₀ = −0.25"], [S1, S2]):
        r = respuestas[a0]
        for ax, columna in zip(axes, [0, 1]):
            mean, se = r["mean"][:, columna], r["se"][:, columna]
            ax.plot(t, mean, label=etiqueta, **estilo)
            ax.fill_between(t, mean - 1.96 * se, mean + 1.96 * se, color=estilo["color"], alpha=.14)
    axes[0].set_ylabel("Consumo: diferencia (% de c̄)")
    axes[1].set_ylabel("Inversión: diferencia (% de ȳ)")
    for ax in axes:
        ax.axhline(0, color=NOTA, lw=.7)
        ax.set_xlabel("Trimestres tras el choque de volatilidad")
    axes[1].legend(frameon=False, fontsize="small")
    guardar(fig, "nb/fig_rbc_incertidumbre_estocastica.pdf")


def main():
    pd.set_option("display.width", 140)
    momentos = momentos_ptf()
    print(momentos.round(8).to_string(index=False))
    sv_fine, diagnostico, impactos, controles = resolver()
    print(diagnostico.to_string())
    print(impactos.round(6).to_string(index=False))
    print("Controles:", controles)
    respuestas, tabla, tabla_piso = girfs(sv_fine)
    print(tabla.round(5).to_string(index=False))
    print(tabla_piso.round(3).to_string(index=False))
    comprobar_laminas(momentos, impactos, respuestas)
    figura(respuestas)
    return dict(momentos=momentos, impactos=impactos, girf=tabla, piso=tabla_piso)


if __name__ == "__main__":
    main()
