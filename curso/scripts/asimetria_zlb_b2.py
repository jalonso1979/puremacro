"""Mazo B2: asimetría de los choques de demanda en el límite cero.

El NK de tres ecuaciones de ``modelos/nk_zlb_ref.mod`` (Taylor) y
``modelos/nk_zlb_cons.mod`` (tasa clavada en el piso) recibe choques de demanda de
+2.5% y -2.5%. OccBin (Guerrieri e Iacoviello, 2015) cambia de régimen cuando la
tasa nocional cae por debajo de -r_ss; la contrafactual lineal deja que la tasa
siga bajando. Imprime las cifras de la lámina «El límite cero inferior (ZLB) y la
asimetría macroeconómica» y dibuja ``graphs/nb/fig_occbin_zlb_asymmetry.pdf``.
Es la sección 1 del cuaderno T02_D, archivado el 1-dic-2026.

Uso desde la raíz del repositorio:
    python3 -m scripts.asimetria_zlb_b2
    python3 -m scripts.figuras_en scripts.asimetria_zlb_b2
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from puremacro.dsge import OccBinConstraint, load_mod, solve_occbin

from figuras_curso import FLECHA, LAMINA, NOTA, RECESION, S1, S2, SPINE, etiquetar, guardar, setup_style

RAIZ = Path(__file__).resolve().parent.parent
MODELOS = RAIZ / "modelos"
HORIZONTE = 30
CHOQUE = 0.025  # choque de demanda eps_g del 2.5%


def trayectorias(horizonte: int = HORIZONTE, choque: float = CHOQUE) -> dict:
    """OccBin ante +choque y -choque, y la contrafactual lineal ante -choque."""
    ref = load_mod(MODELOS / "nk_zlb_ref.mod")
    # El régimen del piso fija r = -r_ss y por sí solo incumple Blanchard–Kahn: solo
    # está definido como tramo de la senda por partes, cuyo final da el régimen de
    # referencia. strict=False devuelve sus matrices en vez de lanzar la excepción.
    cons = load_mod(MODELOS / "nk_zlb_cons.mod", strict=False)
    r_ss = float(ref._params["r_ss"])
    piso = OccBinConstraint(variable="r", threshold=-r_ss, operator="<")
    pos = solve_occbin(ref, cons, piso, shock_sequence=np.array([0.0, choque]), horizon=horizonte)
    neg = solve_occbin(ref, cons, piso, shock_sequence=np.array([0.0, -choque]), horizon=horizonte)

    # Contrafactual lineal: la regla de Taylor del régimen de referencia sin piso.
    dr = ref.decision_rules()
    variables = list(ref.variables)
    P = np.zeros((len(variables), len(variables)))
    for s in ref.states:
        P[:, variables.index(s)] = dr.ghx[s].to_numpy()
    lineal = np.zeros((horizonte, len(variables)))
    lineal[0] = dr.ghu.to_numpy() @ np.array([0.0, -choque])
    for t in range(1, horizonte):
        lineal[t] = P @ lineal[t - 1]
    lin = pd.DataFrame(lineal, columns=variables)

    assert pos.converged and neg.converged, "OccBin no convergió"
    assert neg.regimes[-1] == 0, "la senda debe terminar en el régimen de referencia"
    assert np.all(neg["r"].to_numpy() >= -r_ss - 1e-10), "la tasa cruzó el piso"
    assert pos.binding_periods == 0
    # Sin piso, el modelo lineal es simétrico: la contrafactual es el espejo de +choque.
    np.testing.assert_allclose(lin[["y", "pi", "r"]].to_numpy(),
                               -pos.path[["y", "pi", "r"]].to_numpy(), atol=1e-12)
    return dict(pos=pos, neg=neg, lin=lin, r_ss=r_ss)


def cifras(res: dict) -> dict:
    """Lo que la lámina escribe con letra (impacto, t = 1)."""
    pos, neg, lin, r_ss = res["pos"], res["neg"], res["lin"], res["r_ss"]
    salida = dict(
        brecha_pos=100 * float(pos["y"].iloc[0]),
        brecha_lineal=100 * float(lin["y"].iloc[0]),
        brecha_occbin=100 * float(neg["y"].iloc[0]),
        tasa_pos=400 * (r_ss + float(pos["r"].iloc[0])),
        tasa_lineal=400 * (r_ss + float(lin["r"].iloc[0])),
        tasa_occbin=400 * (r_ss + float(neg["r"].iloc[0])),
        trimestres_piso=int(neg.binding_periods),
        regimenes=list(neg.regimes),
    )
    salida["razon_asimetria"] = abs(salida["brecha_occbin"]) / salida["brecha_pos"]
    # Cifras que imprime la lámina 25 del Mazo 8.
    assert (round(salida["brecha_pos"], 2), round(salida["brecha_occbin"], 2),
            salida["trimestres_piso"]) == (3.78, -10.91, 6), salida
    return salida


def figura(res: dict) -> None:
    """Cuatro paneles a ranura «completa»: brecha, inflación, tasa nominal y tasa real."""
    pos, neg, lin, r_ss = res["pos"], res["neg"], res["lin"], res["r_ss"]
    setup_style()
    t = np.arange(1, HORIZONTE + 1)  # el trimestre 1 es la fecha del choque
    fig, axes = plt.subplots(2, 2, sharex=True, figsize=LAMINA["completa"], layout="constrained")
    for ax in axes.flat:
        ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(4))
    lw_lin = plt.rcParams["lines.linewidth"] * 0.75
    etiq = ("+2.5%", "−2.5% lineal", "−2.5% OccBin")

    def tres(ax, a, b, c, x=t):
        ax.plot(x, a, label=etiq[0], **S2)
        ax.plot(x, b, label=etiq[1], color=NOTA, linestyle=":", linewidth=lw_lin)
        ax.plot(x, c, label=etiq[2], **S1)

    ax = axes[0, 0]
    tres(ax, 100 * pos["y"], 100 * lin["y"], 100 * neg["y"])
    ax.axhline(0, color=SPINE, linestyle=":", linewidth=0.8)
    ax.set_title("A. Brecha de producto (%)")
    etiquetar(ax)

    ax = axes[0, 1]
    tres(ax, 400 * pos["pi"], 400 * lin["pi"], 400 * neg["pi"])
    ax.axhline(0, color=SPINE, linestyle=":", linewidth=0.8)
    ax.set_title("B. Inflación (% an.)")
    etiquetar(ax)

    ax = axes[1, 0]
    tres(ax, 400 * (r_ss + pos["r"]), 400 * (r_ss + lin["r"]), 400 * (r_ss + neg["r"]))
    ax.axhline(0, color=SPINE, linestyle="-", linewidth=1.0, alpha=0.6)
    ax.axvspan(0.5, neg.binding_periods + 0.5, color=RECESION, lw=0)
    ax.annotate(f"ZLB: {neg.binding_periods} trim.", xy=(neg.binding_periods + 0.5, 13.0),
                xytext=(4, 0), textcoords="offset points", ha="left", va="center", color=NOTA)
    ax.set_xlabel("Trimestre (t)")
    ax.set_title("C. Tasa nominal (% an.)")
    etiquetar(ax)

    # Tasa real ex ante: r_t - E_t pi_{t+1}, en nivel anualizado.
    ax = axes[1, 1]
    real = [400 * (d["r"].to_numpy()[:-1] - d["pi"].to_numpy()[1:] + r_ss) for d in (pos, lin, neg)]
    tres(ax, *real, x=t[:-1])
    ax.axhline(400 * r_ss, color=SPINE, linestyle=":", linewidth=0.8)
    # La recta natural se nombra desde el hueco de arriba: junto a su trazo la tapan las sendas.
    ax.annotate(f"Natural ({400 * r_ss:.0f}%)", xy=(10.0, 400 * r_ss), xytext=(9.0, 8.6),
                ha="left", va="center", color=NOTA, arrowprops=FLECHA)
    ax.set_xlabel("Trimestre (t)")
    ax.set_title("D. Tasa real ex ante (% an.)")
    etiquetar(ax)
    guardar(fig, "nb/fig_occbin_zlb_asymmetry.pdf")


def main() -> dict:
    res = trayectorias()
    c = cifras(res)
    print(f"Impacto (t=1), brecha de producto: +2.5% {c['brecha_pos']:+.2f}%; "
          f"-2.5% lineal {c['brecha_lineal']:+.2f}%; -2.5% OccBin {c['brecha_occbin']:+.2f}%")
    print(f"Tasa nominal anualizada al impacto: {c['tasa_pos']:.2f}%, {c['tasa_lineal']:.2f}%, "
          f"{c['tasa_occbin']:.2f}%")
    print(f"Trimestres en el piso: {c['trimestres_piso']}; regímenes {c['regimenes']}")
    print(f"Razón de asimetría |y_neg|/y_pos: {c['razon_asimetria']:.2f}")
    figura(res)
    return c


if __name__ == "__main__":
    main()
