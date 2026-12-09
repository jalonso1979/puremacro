"""Medición del ciclo del Mazo 4. Desde la raíz: python -m scripts.evidencia_rbc_a4."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import t as student_t
from statsmodels.tsa.filters.hp_filter import hpfilter
from statsmodels.tsa.stattools import coint
from statsmodels.tsa.api import VAR

from scripts.ciclos_rbc_a4 import DATA, hamilton_cycle, margenes_laborales, series_eeuu
from figuras_curso import LAMINA, guardar, setup_style


def hp(s):
    return hpfilter(s, 1600)[0]


def correlaciones():
    niveles = series_eeuu(por_persona=False)
    transformaciones = [("HP", hp, "-", "0.08"), ("Hamilton", hamilton_cycle, "--", "0.33"),
                        ("Δ log", lambda x: x.diff(), ":", "0.43")]
    columnas = [("y", "prod", "PIB", "Producto/hora"), ("c", "c", "Consumo", "Consumo"),
                ("i", "i", "Inversión", "Inversión"), ("l", "l", "Horas", "Horas")]
    fig, axes = plt.subplots(2, 4, figsize=LAMINA["completa"], sharey=True)
    for nombre, transformar, trazo, gris in transformaciones:
        d = niveles.apply(transformar).dropna()
        for j, (superior, inferior, titulo_a, titulo_b) in enumerate(columnas):
            ax, bx = axes[:, j]
            ax.plot(range(1, 13), [d[superior].autocorr(k) for k in range(1, 13)],
                    ls=trazo, color=gris, linewidth=1.45, label=nombre)
            bx.plot(range(-6, 7), [d[inferior].shift(-k).corr(d.y) for k in range(-6, 7)],
                    ls=trazo, color=gris, linewidth=1.45)
            ax.set_title(titulo_a, fontsize=8)
            bx.set_title(titulo_b, fontsize=8)
    for ax in axes.flat:
        ax.axhline(0, color="0.60", lw=.65, zorder=0)
        ax.set_yticks([-.5, 0, .5, 1])
        ax.set_ylim(-.59, 1.06)
        ax.tick_params(labelsize=7, pad=1)
    for ax, bx in axes.T:
        ax.set_xticks([1, 4, 8, 12])
        bx.set_xticks([-6, -3, 0, 3, 6])
        bx.axvline(0, color=".65", ls=":", lw=.65, zorder=0)
    axes[0, 0].set_ylabel("Autocorrelación", fontsize=8)
    axes[1, 0].set_ylabel("Correl. con PIB", fontsize=8)
    fig.subplots_adjust(left=.093, right=.99, top=.83, bottom=.09, hspace=.79, wspace=.20)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=3, frameon=False,
               loc="upper center", bbox_to_anchor=(.52, 1.035), handlelength=2.8, fontsize=8)
    guardar(fig, "fig_a4_ciclo_tres_filtros.pdf")


def consumo_internacional():
    datos = pd.read_csv(DATA / "qna_gasto.csv", parse_dates=["date"]).set_index("date").sort_index()
    resultados = []
    for pais, g in datos.loc["1995":"2019"].groupby("code"):
        series = pd.DataFrame({"y": g.gdp / g.gdp_defl, "c": g.cons_hh / g.cons_hh_defl}).dropna()
        if series.empty:
            continue
        if len(series) != len(pd.date_range(series.index[0], series.index[-1], freq="QS")):
            raise ValueError(f"Muestra discontinua: {pais}")
        ciclos = np.log(series).apply(hp)
        resultados.append(
            (pais, series.index[0].year, len(series), ciclos.c.std() / ciclos.y.std())
        )
    res = pd.DataFrame(resultados, columns=["pais", "inicio", "n", "sc_sy"]).sort_values("sc_sy")
    res.to_csv(DATA / "a4_consumo_paises.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=LAMINA["ancha"], sharex=True, layout="constrained")
    for ax, grupo in zip(axes, np.array_split(res.to_numpy(), 3)):
        for j, (pais, inicio, n, ratio) in enumerate(grupo):
            ax.hlines(j, 0, ratio, color="0.76", lw=0.8)
            ax.plot(ratio, j, "D" if pais in ("MEX", "CHL") else "o", color="0.15", ms=2.8)
            ax.text(
                ratio + 0.075,
                j,
                f"{ratio:.2f}",
                va="center",
                fontsize=6.6,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.15},
            )
        ax.set_yticks(
            range(len(grupo)), [str(x[0]) + (" *" if x[2] < 100 else "") for x in grupo], fontsize=7
        )
        ax.invert_yaxis()
        ax.axvline(1, color="0.4", ls="--", lw=0.8)
        ax.set_xlim(0, res.sc_sy.max() + 0.65)
        ax.set_xticks([0, 1, 2])
    axes[1].set_xlabel("σ(consumo) / σ(PIB)")
    guardar(fig, "fig_a4_consumo_paises.pdf")
    return res


def niveles_tecnologicos():
    """Log-PTF, eficiencia del equipo y PIB por persona en la muestra común."""

    def fred(code):
        return (
            pd.read_csv(DATA / f"{code}.csv", index_col=0, parse_dates=True)[code]
            .resample("QS")
            .mean()
        )

    fer = pd.read_csv(DATA / "fernald_tfp.csv", index_col="date", parse_dates=True)
    # Fernald entrega variaciones logarítmicas en % a tasa anual.
    niveles = (
        pd.DataFrame(
            {
                "a": (fer.dtfp_util / 400).cumsum(),
                "q": -np.log(fred("PERIC")),
                "y": np.log(fred("GDPC1") / fred("CNP16OV")),
            }
        )
        .loc["1948":"2019"]
        .dropna()
    )
    return niveles


def tecnologias():
    """Proxies, VAR en crecimientos y diagnóstico de cointegración en niveles."""
    niveles = niveles_tecnologicos()
    ciclos = niveles.apply(hp)
    obs = ciclos[["y", "q", "a"]].copy()
    obs.index = obs.index.to_period("Q")
    obs.to_csv(DATA / "a4_tecnologias_obs.csv", index_label="date")
    var = VAR(niveles[["a", "q"]].diff().dropna()).fit(1)
    eg = coint(niveles.a, niveles.q, trend="ct", autolag="aic")
    innov = {}
    for x in ["a", "q"]:
        coef = np.polyfit(ciclos[x].iloc[:-1], ciclos[x].iloc[1:], 1)
        eps = ciclos[x].iloc[1:].values - np.polyval(coef, ciclos[x].iloc[:-1])
        innov[x] = (coef[0], eps.std(ddof=2))
    print(
        "VAR(1) en crecimientos (filas de respuesta a, q):",
        var.coefs[0],
        "DE innovaciones",
        np.sqrt(np.diag(var.sigma_u)),
        "correlación",
        var.resid.corr().iloc[0, 1],
        "Engle-Granger con tendencia",
        eg[:2],
        "AR de ciclos HP",
        innov,
    )
    return innov


def cunas_precios():
    w = pd.read_csv(DATA / "wedges_bca_1995_2025.csv", parse_dates=["date"])
    p = pd.read_csv(DATA / "qna_gasto.csv", parse_dates=["date"])
    d = w.merge(
        p[["code", "date", "cons_hh_defl", "inv_equip_defl"]],
        on=["code", "date"],
        validate="one_to_one",
    )
    filas = []
    for pais, g in d.query("'1995' <= date < '2020'").groupby("code"):
        g = g.set_index("date").sort_index()
        # El archivo guarda log(MPL/MRS). Usamos log(1-tau_l) = -logS.
        cols = pd.DataFrame(
            {
                "A": g.logA,
                "H": np.log(g.H),
                "S": -g.logS,
                "Y": np.log(g.Y),
                "q": np.log(g.cons_hh_defl / g.inv_equip_defl),
            }
        )
        # Si la serie de horas usada no cubre toda la muestra no hay PTF ni factor
        # laboral (Corea del Sur: la serie de la OIT empieza en 2000): esas columnas quedan vacías.
        horas = bool(cols[["A", "H", "S"]].notna().all(axis=None))
        base = cols[["A", "H", "S", "Y"]].apply(hp) if horas else \
            cols[["Y"]].apply(hp).reindex(columns=["A", "H", "S", "Y"])
        datos = cols.dropna() if horas else cols.iloc[:0]
        rqH = rqS = np.nan
        if len(datos) >= 20:
            assert len(pd.date_range(datos.index[0], datos.index[-1], freq="QS")) == len(datos)
            c = datos.apply(hp)
            rqH, rqS = c.q.corr(c.H), c.q.corr(c.S)
        filas.append(
            [
                pais,
                len(g),
                int(g.use_hours.iloc[0]),
                100 * base.Y.std(),
                base.A.std() / base.Y.std(),
                base.S.std() / base.Y.std(),
                base.Y.corr(base.A),
                base.Y.corr(base.S),
                base.A.corr(base.H),
                rqH,
                base.A.corr(base.S),
                rqS,
                len(datos),
            ]
        )
    res = pd.DataFrame(
        filas,
        columns=[
            "pais",
            "n",
            "horas_observadas",
            "sy",
            "sA_sy",
            "sS_sy",
            "rYA",
            "rYS",
            "rAH",
            "rqH",
            "rAS",
            "rqS",
            "n_q",
        ],
    )
    res.to_csv(DATA / "a4_cunas_precios.csv", index=False)
    return res


def persistencia_cunas_espana():
    """Posterior de la persistencia de dos cuñas medidas, condicional al primer trimestre."""
    panel = pd.read_csv(DATA / "wedges_bca_1995_2025.csv", parse_dates=["date"])
    esp = panel.loc[(panel.code == "ESP") & panel.date.between("1995-01-01", "2019-10-01")]
    esp = esp.set_index("date").sort_index()
    if not esp.index.equals(pd.date_range("1995-01-01", "2019-10-01", freq="QS")):
        raise ValueError("Se requiere la muestra española de 100 trimestres consecutivos")
    filas = []
    for nombre, medida in [("Eficiencia", esp.logA), ("Trabajo", -esp.logS)]:
        ciclo = hp(medida).to_numpy()
        x, y = ciclo[:-1], ciclo[1:]
        xx = x @ x
        rho_mco = (x @ y) / xx
        residuos = y - rho_mco * x
        # rho uniforme en (-1,1); s² ~ IG(2, .01²), parámetro de escala.
        # Al integrar s², rho tiene una t de Student truncada por la estacionariedad.
        gl = len(y) + 2 * 2 - 1
        escala = np.sqrt((2 * .01**2 + residuos @ residuos) / (gl * xx))
        posterior = student_t(df=gl, loc=rho_mco, scale=escala)
        p_min, p_max = posterior.cdf([-1., 1.])
        cuantiles = posterior.ppf(p_min + np.array([.05, .5, .95]) * (p_max - p_min))
        filas.append([nombre, len(y), *cuantiles])
    return pd.DataFrame(filas, columns=["cuna", "transiciones", "p05", "mediana", "p95"])


if __name__ == "__main__":
    setup_style()
    correlaciones()
    con = consumo_internacional()
    print(
        "Consumo",
        len(con),
        "países, superan 1:",
        sum(con.sc_sy > 1),
        con[con.pais.isin(["MEX", "USA", "ARG", "CHL"])],
    )
    mar = margenes_laborales()
    mar.to_csv(DATA / "a4_margenes_comparables.csv", index=False)
    print(
        mar[
            mar.pais.isin(
                ["USA", "MEX", "DEU", "ESP", "FRA", "ITA", "GBR", "CAN", "SWE", "PRT", "NLD"]
            )
        ]
        .round(3)
        .to_string(index=False)
    )
    tecnologias()
    print(cunas_precios().round(2).to_string(index=False))
    print(persistencia_cunas_espana().round(3).to_string(index=False))
