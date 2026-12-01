"""Comprueba los programas permanentes de dos activos con una reconstrucción independiente.

python -m scripts.verificar_estacionario_usa_a6 resumen.json --estados /ruta/a/estados
El directorio se genera con --estados al resolver la economía. El certificado
usa Qhull para las envolventes de cartera y un histograma para la distribución.
"""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .verificar_portafolio_ge_a6 import household, bottom


def avanzar(mu, pol, P):
    nz = P.shape[0]
    nxt = np.zeros((mu.size // nz, nz))
    for op, prob in pol:
        for a in range(2):
            peso = mu * prob[a]
            for j, w in [(op.j0[a], 1 - op.q[a]), (op.j1[a], op.q[a])]:
                ind = (nz * j + np.arange(nz)).ravel()
                nxt += np.bincount(
                    ind, weights=(peso * w).ravel(), minlength=mu.size
                ).reshape(nxt.shape)
    return (nxt @ P).reshape(mu.shape)


def anualidad(pol, P, beta, flujo):
    a = np.zeros_like(flujo)
    nz = P.shape[0]
    for t in range(2000):
        ev = a.reshape(-1, nz) @ P.T
        new = flujo.copy()
        for op, peso in pol:
            for j in range(2):
                l = op.j0[j]
                h = op.j1[j]
                f = op.q[j]
                new += (
                    beta
                    * peso[j]
                    * ((1 - f) * ev[l, np.arange(nz)] + f * ev[h, np.arange(nz)])
                )
        if abs(new - a).max() < 5e-13:
            return new
        a = new
    raise RuntimeError("No converge la anualidad")


def audit(path, states):
    report = json.loads(path.read_text())
    p = report["calibracion"]
    a = p["alpha"]
    dep = p["delta"]
    beta = p["beta"]
    psi = p["psi"]
    out = {}
    hs = dict(dual_value=0.0, household_budget=0.0, hours_optimality=0.0, dual_states=0)
    res0 = report["regimenes"]["Base"]
    v0 = mu0 = ann = groups = None
    for name, res in report["regimenes"].items():
        with np.load(states / (name + ".npz")) as st:
            b, k, z, P = st["b"], st["k"], st["z"], st["P"]
            shape = (len(b), len(k), len(z))
            v = st["v"].reshape(shape)
            mu = st["mu"].reshape(shape)
        nz = len(z)
        pz = np.linalg.solve(
            np.vstack([P.T[:-1] - np.eye(nz)[:-1], np.ones(nz)]),
            np.r_[np.zeros(nz - 1), 1.0],
        )
        q = np.clip((0.2 - np.r_[0.0, pz.cumsum()[:-1]]) / pz, 0, 1)
        aw = np.array([1 - p["acceso"], p["acceso"]])[:, None, None, None]
        r, w, tax, offer, s = (res[x] for x in ["r", "w", "tau", "pago", "spread"])
        common = dict(tax=tax, checks=hs, beta_h=beta, psi_h=psi, spread_h=s)
        free = household(b, k, z, P, v, r, w, **common)
        if name == "Base":
            pol = [(free, aw)]
            mclaim = 0.0
        else:
            sub = household(
                b,
                k,
                z,
                P,
                v,
                r,
                w,
                payment=offer,
                piso=res["umbral_horas"] / 80,
                **common
            )
            take = sub.v >= free.v
            pol = [(free, aw * (1 - q * take)), (sub, aw * q * take)]
            mclaim = np.sum(mu * aw * q * take)
        utilidad = sum(
            np.sum(pr * (-1 / o.c - psi * o.h**3 / 3), axis=0) for o, pr in pol
        )
        val = sum(np.sum(pr * o.v, axis=0) for o, pr in pol)
        c = sum(np.sum(pr * o.c, axis=0) for o, pr in pol)
        hours = sum(np.sum(pr * o.h, axis=0) for o, pr in pol)
        nxt = avanzar(mu, pol, P)
        b0 = np.sum(mu * b[:, None, None])
        k0 = np.sum(mu * k[None, :, None])
        K = b0 + k0
        C = (mu * c).sum()
        L = np.sum(mu * hours * z)
        H = np.sum(mu * hours)
        Y = K**a * L ** (1 - a)
        B = offer * mclaim
        errs = dict(
            Bellman=np.max(abs(val - v)),
            invariancia=np.abs(nxt - mu).sum(),
            masa=abs(mu.sum() - 1),
            elegibilidad=abs(np.sum(mu * q) - 0.2),
            salario=abs(w - (1 - a) * Y / L),
            renta=abs(r - a * Y / K + dep),
            log_K_L=abs(np.log(K / L / (a / (dep + r)) ** (1 / (1 - a)))),
            bienes=abs(Y - dep * K - C - s * b0),
            recaudacion=abs(tax * C - B),
            gasto=abs(B - (0 if name == "Base" else p["presupuesto"])),
            agregados=np.max(
                abs(
                    np.array([C, H, L, Y, K, b0, k0, mclaim])
                    - np.array(
                        [
                            res[x]
                            for x in ["C", "H", "L", "Y", "K", "b", "k", "masa_cobro"]
                        ]
                    )
                )
            ),
        )
        if name == "Base":
            mu0, v0 = mu, v
            u0 = np.sum(mu0 * utilidad)
            i0 = sum(np.sum(mu0 * pr / o.c) for o, pr in pol)
            flow = sum(np.sum(pr / o.c, axis=0) for o, pr in pol)
            ann = anualidad(pol, P, beta, flow)
            q1 = bottom(b, k, mu)
            low = b[:, None, None] <= w * L / 24
            rich = k[None, :, None] >= w * L / 12
            groups = {
                "Todos": 1.0,
                "Q1_patrimonio": q1,
                "Q2_Q5_patrimonio": 1 - q1,
                "pobres_al_dia": low & ~rich,
                "ricos_al_dia": low & rich,
                "con_liquidez": ~low,
            }
        du = np.sum(mu * utilidad) - u0
        ce_inv = 100 * du / (i0 - du)
        if "cev_estacionario_pct" in res:
            errs["bienestar_invariante_pct"] = abs(ce_inv - res["cev_estacionario_pct"])
        ce = {}
        for gn, memb in groups.items():
            gain = np.sum(mu0 * memb * (v - v0))
            ce[gn] = 100 * gain / (np.sum(mu0 * memb * ann) - gain)
        errs["bienestar_pct"] = max(
            abs(x - res["grupos_base_comun"][gn]["cev_por_ciento"])
            for gn, x in ce.items()
        )
        out[name] = dict(errores=errs, cev_por_ciento=ce, cev_estacionario_pct=ce_inv)
    e = max(max(g["errores"].values()) for g in out.values())
    max_error = max(e, hs["dual_value"], hs["hours_optimality"], hs["household_budget"])
    return dict(
        resumen_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        malla=report["malla"],
        max_error=max_error,
        tolerancia=2e-6,
        verificado=bool(max_error < 2e-6),
        hogares=hs,
        regimenes=out,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resumen", type=Path)
    parser.add_argument("--estados", type=Path, required=True)
    parser.add_argument("--salida", type=Path)
    args = parser.parse_args()
    info = audit(args.resumen, args.estados)
    data = json.dumps(info, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if args.salida:
        args.salida.write_text(data)
    print(data, end="")
    if not info["verificado"]:
        raise SystemExit(1)
