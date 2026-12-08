"""Distribuciones estacionarias comparables de empleo, jornada y patrimonio, EE. UU."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.portafolio_ge_a6 import fraccion_patrimonio
from scripts.portafolio_estacionario_usa_a6 import Calibracion, DATOS, malla
from scripts.reglas_empleo_cartera_a6 import economia, planes

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / (
    "reviews/2026-12-04-ocho-mazos/datos6"
    if (ROOT / "Slides06mav.tex").exists()
    else "outputs/slides6"
)


def momentos(tipo):
    d = json.loads((DATOS / f"a6_reglas_participacion_{tipo}.json").read_text())
    nb, nk, nz = d["malla"]
    p = Calibracion.desde_datos()
    g, _ = malla(nb, nk, p, nz=nz, bmax=50 if nk == 1 else 16, kmax=40)
    b = d["resultados"]["Sin programa"]
    v = np.full((len(g.total), nz), -20.0)
    mu = np.full_like(v, 1 / v.size)
    arg = (b["psi"], b["F"], d["casa"], d["spread"], d["acceso"])
    ss, v, mu = economia(g, p, 0, d["limite"], (b["r"], 0.0, 0.0), v, mu, *arg)
    np.testing.assert_allclose(
        [ss["empleo"], ss["horas_ocupado"], ss["K"]],
        [b["empleo"], b["horas_ocupado"], b["K"]],
        atol=1e-6,
    )
    _, _, _, _, _, hours, _, pr, _ = planes(
        g,
        v,
        b["r"],
        ss["w"],
        0.0,
        0.0,
        0,
        d["limite"],
        b["psi"],
        b["F"],
        d["casa"],
        p.beta,
        d["spread"],
        d["acceso"],
    )
    rows = []
    for label, a, z in [(f"Q{i+1}", i / 5, (i + 1) / 5) for i in range(5)] + [
        ("top1", 0.99, 1.0)
    ]:
        grp = mu * fraccion_patrimonio(g, mu, a, z)
        employed = (grp * pr[1::2]).sum()
        rows.append(
            (
                tipo,
                label,
                100 * (grp * g.total[:, None]).sum() / ss["K"],
                100 * employed / grp.sum(),
                80 * (grp * pr * hours).sum() / employed,
            )
        )
    np.testing.assert_allclose(sum(r[2] for r in rows[:5]), 100)
    return rows


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    tab = pd.DataFrame(
        momentos("un_activo") + momentos("dos_activos"),
        columns=["modelo", "grupo", "riqueza_pct", "empleo_pct", "horas_ocupados"],
    )
    tab.to_csv(OUT / "patrimonio_trabajo_usa.csv", index=False)
    print(tab.round(2).to_string(index=False))
