"""Funciones impulso-respuesta generalizadas (GIRF) del modelo Krusell–Smith y RBC.

Desde MAV:
    python -m scripts.irf_ks_participacion_a6 --salida notebooks/data_curso/a6_ks_irfs.json
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .ciclos_ks_participacion_a6 import (
    intervalo,
    politica_rbc,
    reglas,
    resolver_hogar,
    simular,
)
from .portafolio_estacionario_usa_a6 import Calibracion, DATOS, malla


def _simular_rbc_secuencia(seq, k0, grid, Z, g_rbc, n_rbc, p):
    out = np.empty((len(seq), 4))
    k = k0
    for t, h in enumerate(seq):
        kp = float(np.interp(k, grid, g_rbc[h]))
        ht = float(np.interp(k, grid, n_rbc[h]))
        yt = float(Z[h] * (k**p.alpha) * (ht ** (1 - p.alpha)))
        it = kp - (1 - p.delta) * k
        ct = yt - it
        out[t] = (yt, ct, it, ht)
        k = kp
    return out


def calcular_girfs(
    horizonte: int = 13,
    replicas: int = 4000,
    semilla: int = 20261127,
    archivo_ks: Path | None = None,
) -> dict:
    """Calcula GIRFs esperadas ante +1% de PTF inicial (normalizadas) en KS y RBC."""
    ks = json.loads((archivo_ks or DATOS / "a6_ciclos_ks.json").read_text())
    hogar = json.loads((DATOS / "a6_reglas_participacion_un_activo.json").read_text())
    ref = hogar["resultados"]["Sin programa"]
    casa = float(hogar["casa"])

    p = Calibracion.desde_datos()
    na, nz, nk, ns = ks["malla"]
    micro, pi = malla(na, 1, p, nz=nz, bmax=60)
    agg, _ = malla(3, 1, replace(p, rho=ks["ptf_rho"], sigma=ks["ptf_sigma"]), nz=ns)
    Z, Q = agg.z, agg.P
    a, z, P = micro.b, micro.z, micro.P

    ks_ss, ls_ss = ref["K"], ref["L"]
    kg = ks_ss * np.exp(np.linspace(-0.13, 0.13, nk))
    sf, lab = reglas(np.asarray(ks["leyes"]), kg, ks_ss, ls_ss)
    par = (p.alpha, p.delta, p.beta, ref["psi"], ref["F"], casa)
    V = np.full((ns, nk, na, nz), -20.0)
    _, pol, bellman = resolver_hogar(V, Q, P, kg, a, z, Z, sf, lab, par)

    mu0 = np.zeros((na, nz))
    j0, f0 = intervalo(a, ks_ss)
    mu0[j0] = (1.0 - f0) * pi
    mu0[j0 + 1] = f0 * pi
    centro = ns // 2
    # Estado de referencia tras 350 años con PTF central realizada.
    _, mu_ref = simular(np.full(350, centro), a, z, P, kg, mu0, *pol)

    # RBC con idéntica tecnología, preferencia por horas en el estacionario sin riesgo y PTF.
    rbc_horas = ref["horas"] / 80.0
    r_rbc = 1.0 / p.beta - 1.0
    kl_rbc = (p.alpha / (r_rbc + p.delta)) ** (1.0 / (1.0 - p.alpha))
    k_rbc_ss = rbc_horas * kl_rbc
    c_rbc_ss = k_rbc_ss**p.alpha * rbc_horas ** (1.0 - p.alpha) - p.delta * k_rbc_ss
    psi_rbc = (1.0 - p.alpha) * kl_rbc**p.alpha / (rbc_horas**2 * c_rbc_ss**2)
    grid_rbc = np.linspace(0.70 * k_rbc_ss, 1.35 * k_rbc_ss, 601)
    V_rbc = np.tile(np.log(grid_rbc) * 8.0, (len(Z), 1))
    for _ in range(900):
        vp, flow, g_rbc, n_rbc, _ = politica_rbc(
            V_rbc, grid_rbc, Z, Q, p.alpha, p.delta, p.beta, psi_rbc
        )
        if np.max(np.abs(vp - V_rbc)) < 1e-9:
            break
        for _ in range(18):
            ev = Q @ vp
            vp = flow + p.beta * np.array(
                [np.interp(g_rbc[j], grid_rbc, ev[j]) for j in range(len(Z))]
            )
        V_rbc = vp
    else:
        raise RuntimeError("RBC no convergió en calcular_girfs")

    # Estado inicial del RBC tras 350 años en el estado central.
    k_rbc_ref = float(k_rbc_ss)
    for _ in range(350):
        k_rbc_ref = float(np.interp(k_rbc_ref, grid_rbc, g_rbc[centro]))

    rng = np.random.default_rng(semilla)
    Q_cdf = np.cumsum(Q, axis=1)
    vars_ha = ("Y", "C", "I", "H", "E", "horas_ocupado")
    vars_rbc = ("Y", "C", "I", "H")
    acc_ha = {centro: np.zeros((horizonte, 6)), centro + 1: np.zeros((horizonte, 6))}
    acc_rbc = {centro: np.zeros((horizonte, 4)), centro + 1: np.zeros((horizonte, 4))}
    acc_z = {centro: np.zeros(horizonte), centro + 1: np.zeros(horizonte)}

    for _ in range(replicas):
        u = rng.random(horizonte - 1)
        for h0 in (centro, centro + 1):
            seq = np.empty(horizonte, dtype=int)
            h = h0
            seq[0] = h
            for t in range(1, horizonte):
                h = int(np.searchsorted(Q_cdf[h], u[t - 1]))
                seq[t] = h
            out, _ = simular(seq, a, z, P, kg, mu_ref, *pol)
            K, Kp, L, E, H_tot, C = out.T
            Y = Z[seq] * (K**p.alpha) * (L ** (1.0 - p.alpha))
            inv = Kp - (1.0 - p.delta) * K
            Cmerc = C - casa * (1.0 - E)
            acc_ha[h0] += np.log(np.column_stack([Y, Cmerc, inv, H_tot, E, H_tot / E]))
            rbc_out = _simular_rbc_secuencia(
                seq, k_rbc_ref, grid_rbc, Z, g_rbc, n_rbc, p
            )
            acc_rbc[h0] += np.log(rbc_out)
            acc_z[h0] += np.log(Z[seq])

    dz = (acc_z[centro + 1] - acc_z[centro]) / replicas
    dz0 = float(dz[0])
    escala = 1.0 / dz0
    ha_diff = (acc_ha[centro + 1] - acc_ha[centro]) / replicas * escala
    rbc_diff = (acc_rbc[centro + 1] - acc_rbc[centro]) / replicas * escala

    # Verificar identidad h = H - E al menos a 1e-10
    np.testing.assert_allclose(
        ha_diff[:, 3] - ha_diff[:, 4], ha_diff[:, 5], atol=1e-10
    )

    return dict(
        definicion="GIRF esperadas (cambio porcentual por +1% inicial de PTF), acoplando choques futuros con números aleatorios comunes desde el estado estacionario condicional tras 350 periodos en Z central.",
        malla=ks["malla"],
        bellman=float(bellman),
        horizonte=horizonte,
        replicas=replicas,
        semilla=semilla,
        salto_ptf_inicial_pct=100.0 * dz0,
        t=list(range(horizonte)),
        Z_pct=(dz * escala).tolist(),
        HA={k: ha_diff[:, i].tolist() for i, k in enumerate(vars_ha)},
        RBC={
            **{k: rbc_diff[:, i].tolist() for i, k in enumerate(vars_rbc)},
            "E": [0.0] * horizonte,
            "horas_ocupado": rbc_diff[:, 3].tolist(),
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--horizonte", type=int, default=13)
    ap.add_argument("--replicas", type=int, default=4000)
    ap.add_argument("--semilla", type=int, default=20261127)
    ap.add_argument("--salida", type=Path, required=True)
    args = ap.parse_args()
    res = calcular_girfs(args.horizonte, args.replicas, args.semilla)
    args.salida.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
    for var in ("Y", "C", "I", "H", "E", "horas_ocupado"):
        print(
            f"{var:14s}: HA t=0 {res['HA'][var][0]:+.3f}% (t=4 {res['HA'][var][4]:+.3f}%) | "
            f"RBC t=0 {res['RBC'][var][0]:+.3f}% (t=4 {res['RBC'][var][4]:+.3f}%)"
        )
