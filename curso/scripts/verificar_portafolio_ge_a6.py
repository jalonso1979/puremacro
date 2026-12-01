"""Verifica el equilibrio de dos activos de A6 a los precios de un CSV.

Ejecutar desde MAV: python -m scripts.verificar_portafolio_ge_a6 RUTAS.csv
Con --resumen RESULTADOS.json contrasta también las tres cifras de bienestar.
Parte de la distribución estacionaria y usa su función de valor después del
último año. Mide la distancia entre las distribuciones terminal e inicial.
Reconstruye todas las decisiones con Qhull de SciPy, la distribución por
histogramas y los agregados. El certificado dual contrasta todas las carteras
permitidas, incluidas sus loterías justas, en una muestra de estados de cada
fecha, rama y productividad. El JSON incluye errores de mercado en niveles,
bienestar en puntos base y consumo de impacto por peso de gasto fiscal.
"""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, QhullError

beta = 0.96
psi = 1.8
alpha = 0.36
dep = 0.08
spread = 0.02051
pacc = 0.25


@dataclass
class Choice:
    v: np.ndarray
    c: np.ndarray
    h: np.ndarray
    j0: np.ndarray
    j1: np.ndarray
    q: np.ndarray


def frontier(cost, val, allowed):
    ii = allowed[np.lexsort((-val[allowed], cost[allowed]))]
    jj = ii[np.r_[True, np.diff(cost[ii]) != 0]]
    if len(jj) < 3:
        return jj
    pair = np.column_stack((cost[jj], val[jj]))
    try:
        verts = ConvexHull(pair).vertices
    except QhullError:
        line = np.interp(pair[:, 0], pair[[0, -1], 0], pair[[0, -1], 1])
        if np.allclose(pair[:, 1], line, rtol=1e-14, atol=1e-13):
            return jj[[0, -1]]
        raise
    pos = int(np.where(verts == 0)[0][0])
    backward = np.roll(verts, -pos)[np.r_[0, np.arange(len(verts) - 1, 0, -1)]]
    ix = np.where(backward == len(jj) - 1)[0].item()
    ids = jj[backward[: ix + 1]]
    assert np.all(np.diff(cost[ids]) > 0)
    return ids


def choose(x, M, E, w, z, tax, payment, full, subset, piso=0.0, psi_h=None):
    psi_h = psi if psi_h is None else psi_h
    h = frontier(x, E, subset)
    cst = x[h]
    vf = E[h]
    slope = np.diff(vf) / np.diff(cst)
    assert (np.diff(slope) <= 1e-7).all()
    P = 1 + tax
    wz = w * z
    marginal = np.maximum(slope, 1e-16)
    c = 1 / np.sqrt(P * marginal)
    n = np.ones_like(c) if full else np.clip(np.sqrt(wz / P / psi_h) / c, piso, 1)
    need = P * c - wz * n
    j = np.minimum(np.searchsorted(cst[1:] + need, M + payment), len(h) - 2)
    budget = M + payment
    s = np.clip(budget - need[j], cst[j], cst[j + 1])
    cash = budget - s
    if full:
        n = np.ones_like(s)
    else:
        k = np.sqrt(P * wz / psi_h)
        n = np.clip(2 * k / (cash + np.sqrt(cash * cash + 4 * wz * k)), piso, 1)
    c = (cash + wz * n) / P
    assert np.all(c > 0)
    t = (s - cst[j]) / (cst[j + 1] - cst[j])
    v = -1 / c - psi_h * n**3 / 3 + (1 - t) * vf[j] + t * vf[j + 1]
    return (v, c, n, h[j], h[j + 1], t)


def household(
    b,
    k,
    z,
    Pi,
    V,
    r,
    w,
    tax=0.0,
    payment=0.0,
    full=False,
    checks=None,
    piso=0.0,
    beta_h=None,
    psi_h=None,
    spread_h=None,
):
    beta_h = beta if beta_h is None else beta_h
    psi_h = psi if psi_h is None else psi_h
    spread_h = spread if spread_h is None else spread_h
    nb, nk, nz = V.shape
    E = beta_h * (V.reshape(-1, nz) @ Pi.T)
    cost = (b[:, None] + k).ravel()
    resources = ((1 + r - spread_h) * b[:, None] + (1 + r) * k).ravel()
    ids = np.arange(len(cost))
    shape = (2, nb * nk, nz)
    arr = [np.empty(shape, dtype=np.int32 if j in (3, 4) else float) for j in range(6)]
    for iz in range(nz):
        for currentk in range(-1, nk):
            subset = ids if currentk < 0 else ids[currentk::nk]
            ac = int(currentk < 0)
            vals = choose(
                cost,
                resources[subset],
                E[:, iz],
                w,
                z[iz],
                tax,
                payment,
                full,
                subset,
                piso,
                psi_h,
            )
            if not ac:
                assert np.all(vals[3] % nk == currentk) and np.all(
                    vals[4] % nk == currentk
                )
            assert np.min(vals[5]) >= -1e-12 and np.max(vals[5]) <= 1 + 1e-12
            for out, var in zip(arr, vals):
                out[ac, subset, iz] = var
            if checks is not None:
                # Para cada c,n candidato, el multiplicador 1/[(1+tau)c²] da
                # una cota superior al comparar contra CADA cartera admisible.
                take = np.unique([0, len(subset) // 2, len(subset) - 1])
                value, c, n, j0, j1, mix = (v[take] for v in vals)
                lm = 1 / ((1 + tax) * c**2)
                wage = w * z[iz]
                maximum = np.max(E[subset, iz] - lm[:, None] * cost[subset], axis=1)
                saving = resources[subset[take]] + payment + wage * n - (1 + tax) * c
                upper = -1 / c - psi_h * n**3 / 3 + lm * saving + maximum
                budget_error = saving - (1 - mix) * cost[j0] - mix * cost[j1]
                optimal_n = (
                    np.ones_like(n)
                    if full
                    else np.clip(np.sqrt(lm * wage / psi_h), piso, 1)
                )
                checks["dual_value"] = max(
                    checks["dual_value"], np.max(abs(upper - value))
                )
                checks["household_budget"] = max(
                    checks["household_budget"], np.max(abs(budget_error))
                )
                checks["hours_optimality"] = max(
                    checks["hours_optimality"], np.max(abs(optimal_n - n))
                )
                checks["dual_states"] += len(take)
    return Choice(*(v.reshape(2, nb, nk, nz) for v in arr))


def expected(choice, access=pacc):
    return (1 - access) * choice.v[0] + access * choice.v[1]


def advance(mu, policy, Pi):
    nZ = len(Pi)
    flat = np.zeros((mu.size // nZ, nZ))
    for ac, pr in enumerate([1 - pacc, pacc]):
        for j, m in ((policy.j0[ac], 1 - policy.q[ac]), (policy.j1[ac], policy.q[ac])):
            codes = j * nZ + np.arange(nZ)
            flat += np.bincount(
                codes.ravel(), weights=(m * mu * pr).ravel(), minlength=mu.size
            ).reshape(flat.shape)
    return (flat @ Pi).reshape(mu.shape)


def period(mu, pol, b, k, z):
    d = np.array([1 - pacc, pacc])[:, None, None, None] * mu
    cc = (d * pol.c).sum()
    l = (d * z * pol.h).sum()
    h = (d * pol.h).sum()
    assets = lambda vec: (1 - pol.q) * vec[pol.j0] + pol.q * vec[pol.j1]
    bp = (d * assets(np.repeat(b, len(k)))).sum()
    kp = (d * assets(np.tile(k, len(b)))).sum()
    return np.array([cc, l, h, bp, kp])


def bottom(b, k, mu):
    rank = (b[:, None] + k).ravel()
    rv, grp = np.unique(rank, return_inverse=True)
    w = np.bincount(grp, mu.sum(axis=2).ravel())
    ww = np.cumsum(w)
    f = np.divide(np.clip(0.2 - ww + w, 0, w), w, out=np.zeros_like(w), where=w != 0)
    return f[grp].reshape(len(b), len(k), 1)


def baseline_annuity(mu, q1, stationary, Pi):
    """Suma E[1/c] con pesos beta^t para la población y la cohorte Q1 inicial."""
    moment = (1 - pacc) / stationary.c[0] + pacc / stationary.c[1]
    all_households = (mu * moment).sum() / (1 - beta)
    members = mu * q1
    initial_q1 = 0.0
    discount = 1.0
    while discount * np.max(moment) / (1 - beta) > 1e-11:
        initial_q1 += discount * (members * moment).sum()
        members = advance(members, stationary, Pi)
        discount *= beta
    return np.array([all_households, initial_q1, all_households - initial_q1])


def replay(b, k, z, Pi, mu0, Vss, r, w, tax, payment, rule, checks, base_c):
    T = len(r)
    kl = ((r + dep) / alpha) ** (1 / (alpha - 1))
    q1 = bottom(b, k, mu0)
    frac = np.ones_like(q1) if rule == "universal" else q1
    V = Vss
    path = []
    for j in reversed(range(1, T)):
        pol = household(b, k, z, Pi, V, r[j], w[j], checks=checks)
        path.append(pol)
        V = expected(pol)
        pol.v = None  # En el recorrido hacia delante sólo se necesitan las políticas.
    without = household(b, k, z, Pi, V, r[0], w[0], tax, checks=checks)
    offer = household(
        b, k, z, Pi, V, r[0], w[0], tax, payment, rule == "full", checks=checks
    )
    take = offer.v >= without.v if rule == "full" else np.ones_like(offer.v, dtype=bool)
    with_offer = Choice(
        *(np.where(take, getattr(offer, s), getattr(without, s)) for s in vars(offer))
    )
    inc = np.array([1 - pacc, pacc])[:, None, None, None]
    rate = (mu0 * frac * inc * take).sum()
    g = rate * payment
    gain_q1 = (mu0 * q1 * (expected(with_offer) - Vss)).sum()
    other = with_offer if rule == "universal" else without
    gain_other = (mu0 * (1 - q1) * (expected(other) - Vss)).sum()
    gains = np.array([gain_q1 + gain_other, gain_q1, gain_other])
    spending = {}
    for label, members, plan in (("Q1", q1, with_offer), ("Q2-Q5", 1 - q1, other)):
        per_state = (1 - pacc) * plan.c[0] + pacc * plan.c[1] - base_c
        spending[label] = (mu0 * members * per_state).sum() / g
    eligible_c = (1 - pacc) * with_offer.c[0] + pacc * with_offer.c[1]
    ineligible_c = (1 - pacc) * without.c[0] + pacc * without.c[1]
    change_c = frac * eligible_c + (1 - frac) * ineligible_c - base_c
    impact = period(mu0 * frac, with_offer, b, k, z) + period(
        mu0 * (1 - frac), without, b, k, z
    )
    nxt = advance(mu0 * frac, with_offer, Pi) + advance(mu0 * (1 - frac), without, Pi)
    mu = mu0
    rows = []
    for t in range(T):
        if t == 0:
            c, l, h, bp, kp = impact
        else:
            pol = path[-t]
            c, l, h, bp, kp = period(mu, pol, b, k, z)
            nxt = advance(mu, pol, Pi)
        B = (mu * b[:, None, None]).sum()
        A = (mu * k[None, :, None]).sum()
        K = B + A
        Y = K**alpha * l ** (1 - alpha)
        cash = spread * B
        Kactual = ((b[:, None] + k)[:, :, None] * nxt).sum()
        goods = Y + (1 - dep) * K - (c + bp + kp + cash)
        eqgross = alpha * (K / l) ** (alpha - 1) - dep
        eqw = (1 - alpha) * (K / l) ** alpha
        rows.append(
            (
                K,
                l,
                B,
                A,
                h,
                c,
                bp,
                kp,
                g if t == 0 else 0.0,
                cash,
                w[t] - eqw,
                r[t] - eqgross,
                goods,
                Kactual - bp - kp,
                abs(nxt.sum() - 1),
                np.log(K / l / kl[t]),
            )
        )
        mu = nxt
    return np.array(rows), g - tax * impact[0], mu, gains, spending, change_c


def audit(path, nb, nk, state_path, summary_path=None):
    # Se toman el estado inicial, el gasto común y la senda de precios e impuestos.
    summary_data = None
    if summary_path:
        with open(summary_path, encoding="utf-8") as handle:
            summary_data = json.load(handle)
    default_grid = summary_data.get("malla", (105, 55)) if summary_data else (105, 55)
    nb = default_grid[0] if nb is None else nb
    nk = default_grid[1] if nk is None else nk
    if state_path:
        with np.load(state_path) as archive:
            b, k, z, Pi, mu, V = [
                archive[name] for name in ("b", "k", "z", "P", "mu", "v")
            ]
            r0, w0 = float(archive["r"]), float(archive["w"])
    else:
        from .portafolio_ge_a6 import malla, estacionario

        grid = malla(nb, nk)
        ss = estacionario(grid)
        b, k, z, Pi, mu, V, r0, w0 = (
            grid.b,
            grid.k,
            grid.z,
            grid.P,
            ss["mu"],
            ss["v"],
            ss["r"],
            ss["w"],
        )
    nb, nk, nz = len(b), len(k), len(z)
    assert b[0] == 0 and k[0] == 0 and mu.min() >= 0
    assert np.all(np.diff(b) > 0) and np.all(np.diff(k) > 0)
    mu = mu.reshape(nb, nk, nz)
    V = V.reshape(mu.shape)
    checks = dict(
        dual_value=0.0, household_budget=0.0, hours_optimality=0.0, dual_states=0
    )
    stationary = household(b, k, z, Pi, V, r0, w0, checks=checks)
    base_c = (1 - pacc) * stationary.c[0] + pacc * stationary.c[1]
    q1 = bottom(b, k, mu)
    annuity = baseline_annuity(mu, q1, stationary, Pi)
    L = period(mu, stationary, b, k, z)[1]
    K = (mu * (b[:, None] + k)[:, :, None]).sum()
    ss_errors = dict(
        Bellman=np.max(abs(expected(stationary) - V)),
        masa=abs(advance(mu, stationary, Pi) - mu).sum(),
        salario=abs(w0 - (1 - alpha) * (K / L) ** alpha),
        retorno=abs(r0 - alpha * (K / L) ** (alpha - 1) + dep),
        masa_elegible=abs((mu * q1).sum() - 0.2),
    )
    reports = {}
    comparison = summary_data["programas"] if summary_data else None
    inputs = {Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()}
    if summary_path:
        summary = Path(summary_path)
        inputs[summary.name] = hashlib.sha256(summary.read_bytes()).hexdigest()
    df = pd.read_csv(path)
    B = df.loc[(df.programa == "Q1 completa") & (df.t == 0), "gasto"].item()
    for label, rule in [
        ("Q1 completa", "full"),
        ("Q1 libre", "free"),
        ("Universal", "universal"),
    ]:
        g = df[df.programa == label].sort_values("t")
        if not np.array_equal(g.t, np.arange(len(g))) or g.empty:
            raise ValueError("Fechas incompletas")
        if np.any(g.tau.to_numpy()[1:] != 0) or np.any(g.gasto.to_numpy()[1:] != 0):
            raise ValueError("Cambio del régimen fiscal después del primer periodo")
        payment = {"full": 0.04, "free": 5 * B, "universal": B}[rule]
        rows, gov, terminal, gains, spending, change_c = replay(
            b,
            k,
            z,
            Pi,
            mu,
            V,
            g.r.to_numpy(),
            g.w.to_numpy(),
            g.tau.iloc[0],
            payment,
            rule,
            checks,
            base_c,
        )
        Kpath, Lpath, Bpath, Apath, Hpath, Cpath, Bnext, Anext, grant, cost = rows[
            :, :10
        ].T
        Y = Kpath**alpha * Lpath ** (1 - alpha)
        actual = np.column_stack(
            (Kpath, Lpath, Bpath, Hpath, Cpath, Bnext, Bnext + Anext, Y, grant)
        )
        supplied = g[
            ["K", "L", "b", "H", "C", "b_siguiente", "K_siguiente", "Y", "gasto"]
        ].to_numpy()
        errors = dict(
            zip(
                ("salario", "tasa", "bienes", "ahorro", "masa", "log_K_L"),
                np.max(abs(rows[:, 10:]), axis=0),
            )
        )
        errors.update(
            fisco=abs(gov),
            presupuesto_comun=abs(grant[0] - B),
            ruta_publicada=np.max(abs(actual - supplied)),
            aportes_consumo=abs(
                sum(spending.values()) * grant[0] - (Cpath[0] - (mu * base_c).sum())
            ),
        )
        cev = 10000 * gains / (annuity - gains)
        if comparison:
            stated = comparison[label]
            published = (
                stated["cev"]
                if "cev" in stated
                else [
                    stated["grupos"][group]["cev_pb"]
                    for group in ("Todos", "Q1", "Q2-Q5")
                ]
            )
            errors["bienestar_pb"] = np.max(abs(cev - published))
        reports[label] = dict(
            periodos=len(rows),
            errores=errors,
            capital_terminal_pct=100 * ((Bnext[-1] + Anext[-1]) / K - 1),
            distancia_L1_terminal=abs(terminal - mu).sum(),
            costo_intermediacion_impacto=cost[0],
            bienestar_pb=dict(zip(("Todos", "Q1", "Q2-Q5"), cev)),
            aportes_al_consumo_agregado_por_peso=spending,
        )
        if rule == "universal":
            low_b = b[:, None, None] <= w0 * L / 24
            high_k = k[None, :, None] >= w0 * L / 12
            groups = {}
            for name, members in (
                ("poca_liquidez_poco_iliquido", low_b & ~high_k),
                ("poca_liquidez_alto_iliquido", low_b & high_k),
                ("colchon_liquido", ~low_b),
            ):
                mass = (mu * members).sum()
                per_member = (mu * members * change_c).sum() / (mass * grant[0])
                groups[name] = dict(
                    fraccion=mass, cambio_consumo_por_miembro_por_peso=per_member
                )
            total = sum(
                x["fraccion"] * x["cambio_consumo_por_miembro_por_peso"]
                for x in groups.values()
            )
            errors["grupos_liquidez"] = abs(
                total * grant[0] - (Cpath[0] - (mu * base_c).sum())
            )
            reports[label]["impacto_por_liquidez_inicial"] = groups
    max_error = max(
        np.max(list(ss_errors.values())),
        checks["dual_value"],
        checks["hours_optimality"],
        checks["household_budget"],
        max(max(row["errores"].values()) for row in reports.values()),
    )
    return dict(
        nodos=[nb, nk, nz],
        huellas_sha256=inputs,
        tolerancia=2e-6,
        max_error=max_error,
        verificado=bool(max_error < 2e-6),
        estacionario=ss_errors,
        hogares=checks,
        programas=reports,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "trayectorias", help="CSV completo escrito por portafolio_ge_a6"
    )
    parser.add_argument(
        "--nb", type=int, help="Nodos líquidos (por defecto: los del resumen o 105)"
    )
    parser.add_argument(
        "--nk", type=int, help="Nodos ilíquidos (por defecto: los del resumen o 55)"
    )
    parser.add_argument("--estado", help="NPZ opcional con b,k,z,P,mu,v,r,w iniciales")
    parser.add_argument("--resumen", help="JSON de resultados de portafolio_ge_a6")
    args = parser.parse_args()
    result = audit(args.trayectorias, args.nb, args.nk, args.estado, args.resumen)
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result["verificado"]:
        raise SystemExit(1)
