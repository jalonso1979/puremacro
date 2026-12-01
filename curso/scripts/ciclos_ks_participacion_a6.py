"""Riesgo agregado anual, participación y jornada. Krusell–Smith y RBC.

python -m scripts.ciclos_ks_participacion_a6 --salida notebooks/data_curso/a6_ciclos_ks.json
Malla refinada: añadir --activos 320 --individuales 13 --capital 13 y usar
--salida notebooks/data_curso/a6_ciclos_ks_refinada.json.

Se proyectan por estado de PTF dos reglas de log capital y trabajo, con
histogramas de la distribución individual. El costo de trabajar es exponencial.
E y las horas se eligen después de observar los choques y antes de ahorrar.
La comparación RBC conserva tecnología, descuento, curvatura y elasticidad,
y normaliza la desutilidad para la misma jornada en el estacionario sin riesgo.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit
from scipy.sparse import diags, eye
from scipy.sparse.linalg import spsolve

from .portafolio_ge_a6 import frontera, hogares
from .portafolio_estacionario_usa_a6 import DATOS, Calibracion, malla


@njit
def intervalo(grid, x):
    k = min(len(grid) - 2, max(0, np.searchsorted(grid, x) - 1))
    return k, min(1.0, max(0.0, (x - grid[k]) / (grid[k + 1] - grid[k])))


@njit
def expectativa(V, Q, P, siguiente, kg):
    ns, nk, na, nz = V.shape
    esp = np.empty_like(V)
    for h in range(ns):
        for ik in range(nk):
            j, f = intervalo(kg, siguiente[h, ik])
            mezcla = np.zeros((na, nz))
            for hp in range(ns):
                mezcla += Q[h, hp] * ((1 - f) * V[hp, j] + f * V[hp, j + 1])
            esp[h, ik] = mezcla @ P.T
    return esp


@njit
def hogares_agregados(V, Q, P, kg, a, z, Z, siguiente, lab, par):
    alpha, delta, beta, psi, F, casa = par
    ns, nk, na, nz = V.shape
    forma = (2, ns, nk, na, nz)
    lo = np.zeros(forma, np.int32)
    hi = lo.copy()
    frac = np.zeros(forma)
    prob = np.zeros(forma)
    N = np.zeros_like(V)
    E = np.zeros_like(V)
    C = np.zeros_like(V)
    flujo = np.empty_like(V)
    nv = np.empty_like(V)
    ev = beta * expectativa(V, Q, P, siguiente, kg)
    ids = np.arange(na)
    for h in range(ns):
        for ik in range(nk):
            ratio = kg[ik] / lab[h, ik]
            r = alpha * Z[h] * ratio ** (alpha - 1) - delta
            w = (1 - alpha) * Z[h] * ratio**alpha
            cash = (1 + r) * a
            for j in range(nz):
                cont = ev[h, ik, :, j].copy()
                nodos = frontera(a, cont, ids)
                x0, l0, h0, f0, c0, n0 = hogares(
                    a, cont, nodos, cash, ids, 0.0, 1.0, False, psi, 0.0, 1.0, casa
                )
                x1, l1, h1, f1, c1, n1 = hogares(
                    a, cont, nodos, cash, ids, w * z[j], 1.0, False, psi
                )
                dif = np.maximum(0.0, x1 - x0)
                pr = -np.expm1(-dif / F)
                costo = F * pr - dif * np.exp(-dif / F)
                nv[h, ik, :, j] = x0 + dif - F * pr
                flujo[h, ik, :, j] = (
                    -(1 - pr) / c0 - pr / c1 - pr * psi * n1**3 / 3 - costo
                )
                E[h, ik, :, j] = pr
                N[h, ik, :, j] = pr * n1
                C[h, ik, :, j] = (1 - pr) * c0 + pr * c1
                lo[0, h, ik, :, j] = l0
                lo[1, h, ik, :, j] = l1
                hi[0, h, ik, :, j] = h0
                hi[1, h, ik, :, j] = h1
                frac[0, h, ik, :, j] = f0
                frac[1, h, ik, :, j] = f1
                prob[0, h, ik, :, j] = 1 - pr
                prob[1, h, ik, :, j] = pr
    return nv, flujo, lo, hi, frac, prob, N, E, C


@njit
def evaluar(V, flujo, lo, hi, frac, prob, Q, P, siguiente, kg, beta, n):
    ns, nk, na, nz = V.shape
    for _ in range(n):
        ev = expectativa(V, Q, P, siguiente, kg)
        for h in range(ns):
            for k in range(nk):
                for i in range(na):
                    for j in range(nz):
                        x = 0.0
                        for d in range(2):
                            f = frac[d, h, k, i, j]
                            x += prob[d, h, k, i, j] * (
                                (1 - f) * ev[h, k, lo[d, h, k, i, j], j]
                                + f * ev[h, k, hi[d, h, k, i, j], j]
                            )
                        V[h, k, i, j] = flujo[h, k, i, j] + beta * x
    return V


def resolver_hogar(V, Q, P, kg, a, z, Z, siguiente, lab, par):
    """Bellman con aceleración de Howard para unas leyes agregadas dadas."""
    for _ in range(100):
        nv, flujo, *pol = hogares_agregados(V, Q, P, kg, a, z, Z, siguiente, lab, par)
        error = np.max(abs(nv - V))
        if error < 3e-8:
            return nv, pol, error
        V = evaluar(nv, flujo, *pol[:4], Q, P, siguiente, kg, par[2], 18)
    raise RuntimeError(f"Bellman de los hogares {error}")


@njit
def simular(historia, a, z, P, kg, mu0, lo, hi, frac, prob, N, E, C):
    """Traslada la masa, integrando el empleo y ambas interpolaciones."""
    mu = mu0.copy()
    n = len(historia)
    out = np.empty((n, 6))
    for t in range(n):
        h = historia[t]
        K = (mu * a.reshape((-1, 1))).sum()
        if not kg[0] <= K <= kg[-1]:
            raise ValueError("El capital de la simulación salió de la malla")
        k, fx = intervalo(kg, K)
        sig = np.zeros_like(mu)
        horas = emp = cons = L = 0.0
        for j in range(len(z)):
            for i in range(len(a)):
                masa = mu[i, j]
                if masa == 0.0:
                    continue
                for offset in range(2):
                    ix = k + offset
                    p = masa * (fx if offset else 1 - fx)
                    horas += p * N[h, ix, i, j]
                    L += p * N[h, ix, i, j] * z[j]
                    emp += p * E[h, ix, i, j]
                    cons += p * C[h, ix, i, j]
                    for d in range(2):
                        peso = p * prob[d, h, ix, i, j]
                        f = frac[d, h, ix, i, j]
                        sig[lo[d, h, ix, i, j], j] += peso * (1 - f)
                        sig[hi[d, h, ix, i, j], j] += peso * f
        mu = sig @ P
        out[t] = np.array([K, (mu * a.reshape((-1, 1))).sum(), L, emp, horas, cons])
    return out, mu


def secuencia(P, n, semilla):
    gen = np.random.default_rng(semilla)
    serie = np.empty(n, int)
    h = len(P) // 2
    for t, u in enumerate(gen.random(n)):
        h = np.searchsorted(np.cumsum(P[h]), u)
        serie[t] = h
    return serie


def reglas(coef, kg, ks, ls):
    x = np.log(kg / ks)
    return (
        ks * np.exp(coef[:, 0, None] + coef[:, 1, None] * x),
        ls * np.exp(coef[:, 2, None] + coef[:, 3, None] * x),
    )


def reestimar(datos, historia, ks, ls, ns):
    coef = np.empty((ns, 4))
    for h in range(ns):
        fila = datos[historia == h]
        if len(fila) < 4 or np.ptp(fila[:, 0]) < 1e-8:
            raise ValueError(
                "La muestra no identifica la proyección de capital en todos los estados; aumente --entrenamiento."
            )
        x = np.column_stack([np.ones(len(fila)), np.log(fila[:, 0] / ks)])
        coef[h, :2] = np.linalg.lstsq(x, np.log(fila[:, 1] / ks), rcond=None)[0]
        coef[h, 2:] = np.linalg.lstsq(x, np.log(fila[:, 2] / ls), rcond=None)[0]
    return coef


@njit
def politica_rbc(V, grid, Z, Q, alpha, delta, beta, psi):
    ns, nk = V.shape
    nf = np.zeros_like(V)
    nueva = V.copy()
    savings = V.copy()
    labor = V.copy()
    cons = V.copy()
    ev = beta * (Q @ V)
    for h in range(ns):
        pendientes = np.diff(ev[h]) / np.diff(grid)
        for k, capital in enumerate(grid):
            prod = Z[h] * capital**alpha
            # El valor del planificador es cóncavo en K. Si el máximo está en
            # un quiebre, el consumo se recalcula con su presupuesto exacto.
            left = 0
            right = nk - 2
            while left < right:
                j = (left + right) // 2
                m = max(pendientes[j], 1e-15)
                n = min(1.0, (m * (1 - alpha) * prod / psi) ** (1 / (2 + alpha)))
                s = (1 - delta) * capital + prod * n ** (1 - alpha) - 1 / np.sqrt(m)
                if s > grid[j + 1]:
                    left = j + 1
                else:
                    right = j
            j = left
            m = max(pendientes[j], 1e-15)
            n = min(1.0, (m * (1 - alpha) * prod / psi) ** (1 / (2 + alpha)))
            s = min(
                grid[j + 1],
                max(
                    grid[j],
                    (1 - delta) * capital + prod * n ** (1 - alpha) - 1 / np.sqrt(m),
                ),
            )
            a = 0.0
            b = 1.0
            for _ in range(44):
                n = (b + a) / 2
                c = (1 - delta) * capital + prod * n ** (1 - alpha) - s
                if c <= 0 or psi * n ** (2 + alpha) * c * c < (1 - alpha) * prod:
                    a = n
                else:
                    b = n
            n = (a + b) / 2
            c = (1 - delta) * capital + prod * n ** (1 - alpha) - s
            nf[h, k] = -1 / c - psi * n**3 / 3
            nueva[h, k] = nf[h, k] + ev[h, j] + pendientes[j] * (s - grid[j])
            savings[h, k], labor[h, k], cons[h, k] = s, n, c
    return nueva, nf, savings, labor, cons


def rbc(historia, Z, Q, p, horas):
    # En EE se fija el mismo tiempo medio de mercado que en la base con hogares heterogéneos.
    r = 1 / p.beta - 1
    kl = (p.alpha / (r + p.delta)) ** (1 / (1 - p.alpha))
    ks = horas * kl
    c = ks**p.alpha * horas ** (1 - p.alpha) - p.delta * ks
    psi = (1 - p.alpha) * kl**p.alpha / (horas**2 * c**2)
    grid = np.linspace(0.70 * ks, 1.35 * ks, 601)
    V = np.tile(np.log(grid) * 8, (len(Z), 1))
    for _ in range(900):
        vp, flow, g, n, cc = politica_rbc(V, grid, Z, Q, p.alpha, p.delta, p.beta, psi)
        error = np.max(abs(vp - V))
        if error < 1e-9:
            break
        for _ in range(18):
            ev = Q @ vp
            vp = flow + p.beta * np.array(
                [np.interp(g[j], grid, ev[j]) for j in range(len(Z))]
            )
        V = vp
    else:
        raise RuntimeError("RBC no convergió")
    # Error Euler de la política en el centro de la malla, sin incluir las
    # fronteras artificiales. Los recursos y el producto marginal se calculan
    # de nuevo a partir de las políticas y los presupuestos.
    errs = []
    for h in range(len(Z)):
        kk = grid[25:-25]
        kp = g[h, 25:-25]
        cp = cc[h, 25:-25]
        futuro = np.zeros_like(kk)
        for j in range(len(Z)):
            nn = np.interp(kp, grid, n[j])
            ccc = np.interp(kp, grid, cc[j])
            R = 1 - p.delta + p.alpha * Z[j] * (kp / nn) ** (p.alpha - 1)
            futuro += Q[h, j] * R / ccc**2
        errs.extend((1 - p.beta * futuro * cp**2).tolist())
    datos = []
    k = ks
    for h in historia:
        if not grid[0] < k < grid[-1]:
            raise ValueError("RBC en la frontera")
        kp = np.interp(k, grid, g[h])
        H = np.interp(k, grid, n[h])
        y = Z[h] * k**p.alpha * H ** (1 - p.alpha)
        I = kp - (1 - p.delta) * k
        datos.append((y, y - I, I, H))
        k = kp
    return np.array(datos), dict(
        psi=psi,
        horas_ee=horas,
        capital_ee=ks,
        bellman=error,
        max_euler_relativo=max(abs(np.asarray(errs))),
    )


def hp(y):
    # Datos anuales; 6.25 = 1600 / 4^4, filtro de Ravn y Uhlig.
    T = len(y)
    D = diags(
        [np.ones(T - 2), -2 * np.ones(T - 2), np.ones(T - 2)],
        [0, 1, 2],
        shape=(T - 2, T),
    )
    return y - spsolve((eye(T) + 6.25 * (D.T @ D)).tocsc(), y)


def momentos(h, recorte=30):
    ciclo = hp(100 * np.log(h))
    if recorte:
        ciclo = ciclo[recorte:-recorte]
    return {
        key: dict(
            de=float(col.std()),
            corr_y=float(np.corrcoef(ciclo[:, 0], col)[0, 1]),
            autocorr=float(np.corrcoef(col[:-1], col[1:])[0, 1]),
        )
        for key, col in zip(["Y", "C", "I", "H", "E", "horas_ocupado"], ciclo.T)
    }


def momentos_eeuu():
    """HP anual en series nacionales reales por adulto, antes de la pandemia."""
    import pandas as pd

    series = {}
    for codigo, frecuencia in (("GDPC1",4), ("PCECC96",4), ("GPDIC1",4), ("CNP16OV",12)):
        s = pd.read_csv(DATOS / f"{codigo}.csv", index_col=0, parse_dates=[0])[codigo]
        s = s.loc["1950":"2019"]
        s = s.groupby(s.index.year)
        if not s.count().eq(frecuencia).all():
            raise ValueError(f"Año incompleto en {codigo}.")
        series[codigo] = s.mean()
    d = pd.DataFrame(series)
    pwt = pd.read_excel(DATOS / "t01_sources/pwt110.xlsx", sheet_name="Data",
                        usecols=["countrycode", "year", "emp", "avh"])
    trabajo = pwt.loc[pwt.countrycode.eq("USA")].set_index("year").reindex(d.index)
    empleo = 1000*trabajo.emp/d.CNP16OV  # millones de ocupados, miles de adultos
    h = np.column_stack([d.GDPC1/d.CNP16OV, d.PCECC96/d.CNP16OV, d.GPDIC1/d.CNP16OV,
                         empleo*trabajo.avh, empleo, trabajo.avh])
    if len(h) != 70 or not np.all(np.isfinite(h) & (h > 0)):
        raise ValueError("Se requieren seis series positivas y completas de 1950 a 2019.")
    np.testing.assert_allclose(np.log(h[:,3]), np.log(h[:,4]) + np.log(h[:,5]))
    return dict(ventana=[1950,2019], anios=len(h), filtro="HP anual 6.25 sobre 100 log",
                fuentes="BEA GDPC1, PCECC96, GPDIC1; BLS CNP16OV; PWT 11.0 emp y avh",
                momentos=momentos(h, recorte=0), sensibilidad_sin_dos_extremos=momentos(h, recorte=2))


def resolver(na, nz, nk, ns, T, prueba, semilla):
    if na < 3 or nk < 3 or nz < 2 or ns < 3 or ns % 2 == 0:
        raise ValueError(
            "Se requieren ≥3 nodos de activos y capital, ≥2 salarios y ≥3 estados agregados impares."
        )
    if min(T, prueba) < 100:
        raise ValueError("Las dos historias deben contener al menos cien periodos.")
    p = Calibracion.desde_datos()
    base = json.loads((DATOS / "a6_reglas_participacion_un_activo.json").read_text())
    s = base["resultados"]["Sin programa"]
    micro, pi = malla(na, 1, p, nz=nz, bmax=60)
    from dataclasses import replace

    agg, _ = malla(3, 1, replace(p, rho=0.85, sigma=0.01), nz=ns)
    Z, Q = agg.z, agg.P
    a, z, P = micro.b, micro.z, micro.P
    par = (p.alpha, p.delta, p.beta, s["psi"], s["F"], base["casa"])
    ks, ls = s["K"], s["L"]
    kg = ks * np.exp(np.linspace(-0.13, 0.13, nk))
    mu0 = np.zeros((na, nz))
    j, fx = intervalo(a, ks)
    mu0[j] = (1 - fx) * pi
    mu0[j + 1] = fx * pi
    V = np.full((ns, nk, na, nz), -20.0)
    coef = np.zeros((ns, 4))
    coef[:, 1] = 0.9
    coef[:, 0] = 0.23 * np.log(Z)
    coef[:, 2] = 0.10 * np.log(Z)
    coef[:, 3] = -0.1
    muestra = secuencia(Q, T + 250, semilla)
    for it in range(55):
        sf, lab = reglas(coef, kg, ks, ls)
        V, pol, bell = resolver_hogar(V, Q, P, kg, a, z, Z, sf, lab, par)
        train, _ = simular(muestra, a, z, P, kg, mu0, *pol)
        nuevo = reestimar(train[250:], muestra[250:], ks, ls, ns)
        delta = max(
            np.max(abs(b / v - 1)) for b, v in zip(reglas(nuevo, kg, ks, ls), (sf, lab))
        )
        if it % 5 == 0:
            print("iter", it, "cambio reglas", round(delta, 7), flush=True)
        if delta < 1e-5:
            break
        coef = 0.55 * nuevo + 0.45 * coef
    else:
        raise RuntimeError(f"No convergieron las reglas: {delta}")
    # Segunda historia independiente. Para la prueba recursiva no se inyecta
    # el capital observado después de la primera fecha.
    historia = secuencia(Q, prueba + 250, semilla + 1)
    d, _ = simular(historia, a, z, P, kg, mu0, *pol)
    d = d[250:]
    hist = historia[250:]
    k, kp, L, E, H, C = d.T
    pred = np.empty(len(k))
    ell = np.empty(len(k))
    actual = k[0]
    for i, h in enumerate(hist):
        ell[i] = ls * np.exp(coef[h, 2] + coef[h, 3] * np.log(k[i] / ks))
        pred[i] = ks * np.exp(coef[h, 0] + coef[h, 1] * np.log(actual / ks))
        actual = pred[i]
    Y = Z[hist] * k**p.alpha * L ** (1 - p.alpha)
    I = kp - (1 - p.delta) * k
    bienes = Y + base["casa"] * (1 - E) - C - I
    mercado = C - base["casa"] * (1 - E)
    ra, ra_info = rbc(historia, Z, Q, p, s["horas"] / 80)
    audit = dict(
        rms_capital_recursivo_pct=np.sqrt(np.mean((100 * (pred / kp - 1)) ** 2)),
        max_capital_recursivo_pct=np.max(abs(100 * (pred / kp - 1))),
        max_trabajo_pct=np.max(abs(100 * (ell / L - 1))),
        rms_trabajo_pct=np.sqrt(np.mean((100 * (ell / L - 1)) ** 2)),
        max_bienes_sobre_y=np.max(abs(bienes / Y)),
        bellman=bell,
        cambio_reglas=delta,
        iteraciones=it + 1,
    )
    if (
        audit["max_capital_recursivo_pct"] > 1.5
        or audit["max_trabajo_pct"] > 1
        or audit["max_bienes_sobre_y"] > 0.0006
    ):
        raise RuntimeError(str(audit))
    # Una distribución heredada común: 350 años con PTF central realizada,
    # pero los hogares siguen anticipando todos los estados en cada fecha.
    _, mu_ref = simular(np.full(350, ns // 2), a, z, P, kg, mu0, *pol)
    sorpresas = []
    for h in range(ns):
        fila, _ = simular(np.array([h]), a, z, P, kg, mu_ref, *pol)
        capital, capital_sig, Lh, Eh, Hh, Ch = fila[0]
        Yh = Z[h] * capital**p.alpha * Lh ** (1 - p.alpha)
        sorpresas.append(
            dict(
                Z=Z[h],
                K=capital,
                K_sig=capital_sig,
                empleo=Eh,
                horas=80 * Hh,
                horas_ocupado=80 * Hh / Eh,
                L=Lh,
                Y=Yh,
                Cmerc=Ch - base["casa"] * (1 - Eh),
            )
        )
    return dict(
        definicion="E obtenida integrando el costo exponencial del empleo. H=E[e*n]. Ahorro antes de Z' y z'. Consumo de mercado excluye producción doméstica. Sigma de un ciclo en 100*log; HP anual 6.25, 250 años de descarte y 30 observaciones en ambos extremos del filtro.",
        parametros=dict(
            alpha=p.alpha,
            delta=p.delta,
            beta=p.beta,
            gamma=2.0,
            frisch=0.5,
            rho_z=p.rho,
            sigma_z=p.sigma,
            psi=s["psi"],
            F=s["F"],
            casa=base["casa"],
            horas_semana=80.0,
        ),
        impactos=sorpresas,
        malla=[na, nz, nk, ns],
        ptf_rho=0.85,
        ptf_sigma=0.01,
        semilla=semilla,
        entrenamiento=T,
        validacion=prueba,
        leyes=coef.tolist(),
        Z=Z.tolist(),
        auditoria=audit,
        rbc_info=ra_info,
        HA=momentos(np.column_stack([Y, mercado, I, H, E, H / E])),
        RBC=momentos(ra[250:]),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for nombre, valor in [
        ("activos", 220),
        ("individuales", 9),
        ("capital", 9),
        ("agregados", 5),
        ("entrenamiento", 2500),
        ("validacion", 5000),
        ("semilla", 26731),
    ]:
        cli.add_argument("--" + nombre, type=int, default=valor)
    cli.add_argument("--salida", type=Path, required=True)
    cli.add_argument("--datos-eeuu", action="store_true", help="Calcula los momentos observados anuales, 1950–2019.")
    args = cli.parse_args()
    res = momentos_eeuu() if args.datos_eeuu else resolver(
        args.activos,
        args.individuales,
        args.capital,
        args.agregados,
        args.entrenamiento,
        args.validacion,
        args.semilla,
    )
    args.salida.write_text(json.dumps(res, indent=2) + "\n")
    print(res["momentos"] if args.datos_eeuu else (res["auditoria"], res["HA"], res["RBC"]))
