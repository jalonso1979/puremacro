"""Correlogramas de empleo y horas procedentes del mismo sector empresarial no agrícola."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scripts.ciclos_rbc_a4 import series_eeuu, hamilton_cycle
from scripts.evidencia_rbc_a4 import hp
from figuras_curso import LAMINA, guardar, setup_style

ROOT = Path(__file__).resolve().parents[1]


def main():
    out = ROOT / (
        "reviews/2026-12-04-ocho-mazos/datos4"
        if (ROOT / "Slides04mav.tex").exists()
        else "outputs/slides4"
    )
    src = ROOT / "reviews/2026-11-29-slides05-1504/margenes_bls.csv"
    if not src.exists():
        src = ROOT / "outputs/slides5/margenes_bls.csv"
    m = pd.read_csv(src, index_col=0, parse_dates=True)
    niv = series_eeuu(por_persona=False)[["y", "l"]].loc["1955":"2007"].copy()
    niv["e"] = np.log(m.PRS85006013)
    niv["h"] = niv.l - niv.e
    assert len(niv) == 212 and niv.notna().all().all()
    np.testing.assert_allclose(
        niv.h.diff().dropna(),
        np.log(m.PRS85006023).diff().loc[niv.index].iloc[1:],
        atol=4e-5,
    )
    setup_style()
    fig, axes = plt.subplots(
        1,
        3,
        figsize=LAMINA["ancha_baja"],
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    rows = []
    for fil, fun, ls in [
        ("HP", hp, "-"),
        ("Hamilton", hamilton_cycle, "--"),
        ("Δ log", lambda x: x.diff(), ":"),
    ]:
        d = niv.apply(fun).dropna()
        for (key, title), ax in zip(
            [("l", "Horas totales"), ("e", "Empleo"), ("h", "Jornada por ocupado")],
            axes,
        ):
            lags = range(-6, 7)
            cor = [d[key].shift(-k).corr(d.y) for k in lags]
            rows.extend((fil, key, k, x) for k, x in zip(lags, cor))
            ax.plot(
                lags,
                cor,
                ls=ls,
                color={"HP": ".1", "Hamilton": ".32", "Δ log": ".48"}[fil],
                lw=1.5,
                label=fil,
            )
            ax.set_title(title)
    for ax in axes:
        ax.axvline(0, color=".65", lw=0.65)
        ax.axhline(0, color=".65", lw=0.65)
        ax.set(xticks=[-6, -3, 0, 3, 6], ylim=(-0.65, 1.04))
    axes[0].set_ylabel("Correlación con el PIB", fontsize=8)
    axes[1].set_xlabel("Trimestres antes o después del PIB", fontsize=8)
    guardar(fig, "fig_a4_margenes_correlograma.pdf")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["filtro", "serie", "k", "rho"]).to_csv(
        out / "correlaciones_margenes.csv", index=False
    )


if __name__ == "__main__":
    main()
