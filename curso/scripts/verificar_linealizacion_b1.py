"""Contrasta las ecuaciones log-lineales del mazo 7 con las IRF de sus modelos en niveles."""

from pathlib import Path

import numpy as np
import pandas as pd
from puremacro.dsge import load_mod

ROOT = Path(__file__).resolve().parents[1]


def verificar(nombre, parametros, choque):
    m = load_mod(ROOT / "modelos" / f"b1_{nombre}.mod", params=parametros)
    ss = m.steady_state
    beta, alpha, delta, rho = 0.99, 0.33, 0.025, 0.95
    opt = m.irf(choque, 25, size=0.007)
    # States in logs (a, z_i) and the depreciation rate d use level changes.
    x = opt.copy()
    for col in x:
        if col not in ("a", "z_i", "deltau", "xi"):
            x[col] /= ss[col]
    now = x.iloc[:-1].reset_index(drop=True)
    nex = x.iloc[1:].reset_index(drop=True)
    prev = x.shift(1, fill_value=0).iloc[:-1].reset_index(drop=True)
    r, sc, si = ss.rk, ss.c / ss.y, ss.i / ss.y
    du = now.get("deltau", 0.0)
    u = now.get("u", 0.0)
    z = now.get("z_i", 0.0)
    res = {
        "produccion": now.y
        - now.a
        - alpha * (prev.k + u)
        - (1 - alpha) * now.l
        - parametros.get("psi", 0) * now.get("h", 0),
        "recursos": now.y - sc * now.c - si * (now.i - z),
        "capital": now.k - (1 - delta) * prev.k - delta * now.i + du,
        "salario": now.w - now.y + now.l,
        "renta": now.rk - now.y + u + prev.k,
        "ptf": now.a
        - rho * prev.a
        - (0.007 if choque == "e_a" else 0) * np.r_[1, np.zeros(len(now) - 1)],
    }
    if "n" in x:
        res["horas"] = now.l - now.n - now.h
        res["jornada"] = 2 * now.h - now.w + now.c
        res["empleo"] = 0.5 * now.n - 3 * now.h
    else:
        res["trabajo"] = now.w - now.c - ss.l / (1 - ss.l) * now.l
    if "u" in x:
        res["utilizacion"] = (
            now.rk - now.get("q", 0) - parametros.get("psi_u", 1) * now.u
        )
        res["desgaste"] = du - r * now.u
    if nombre == "cap_adj":
        phi = parametros["phi_k"]
        res["instalacion"] = now.q + z - phi * delta * (now.i - prev.k)
        res["precio_equipo"] = (
            now.z_i
            - 0.90 * prev.z_i
            - (0.007 if choque == "e_i" else 0) * np.r_[1, np.zeros(len(now) - 1)]
        )
        ajuste = phi * delta**2 * (nex.i - now.k)
    else:
        ajuste = 0.0
    if nombre == "inv_adj":
        res["flujo"] = now.q - parametros["phi_i"] * (
            now.i - prev.i - beta * (nex.i - now.i)
        )
    res["euler"] = (
        now.get("q", 0)
        - now.c
        + nex.c
        - beta * (r * nex.rk + (1 - delta) * nex.get("q", 0) + ajuste)
    )
    filas = [
        (nombre, parametros.get("psi", 0), choque, k, np.max(np.abs(v)))
        for k, v in res.items()
    ]
    if max(f[-1] for f in filas) > 1e-7:
        raise AssertionError(filas)
    return filas


if __name__ == "__main__":
    filas = []
    for nombre, p, shocks in [
        ("cho_cooley", {"psi": 0}, ["e_a"]),
        ("cho_cooley", {"psi": 0.33}, ["e_a"]),
        ("var_util", {"psi_u": 0.404}, ["e_a"]),
        ("cap_adj", {"uso_variable": 1, "phi_k": 4.01, "psi_u": 0.404}, ["e_a", "e_i"]),
        ("inv_adj", {"phi_i": 2.5}, ["e_a"]),
    ]:
        for shock in shocks:
            filas.extend(verificar(nombre, p, shock))
    d = pd.DataFrame(
        filas, columns=["modelo", "semana_capital", "choque", "ecuacion", "residuo_max"]
    )
    out = ROOT / (
        "reviews/2026-12-04-ocho-mazos/datos7"
        if (ROOT / "Slides07mav.tex").exists()
        else "outputs/slides7"
    )
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "linealizaciones_irf.csv", index=False)
    print(d.groupby("modelo").residuo_max.max())
