"""Medición del ciclo del Mazo 4. Desde la raíz: python -m scripts.evidencia_rbc_a4."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import t as student_t
from statsmodels.tsa.filters.hp_filter import hpfilter
from statsmodels.tsa.stattools import coint
from statsmodels.tsa.api import VAR

from scripts.ciclos_rbc_a4 import DATA, hamilton_cycle, margenes_laborales, series_eeuu
from figuras_curso import LAMINA, S1, S2, S3, S4, etiquetas_finales_con_guia, guardar, setup_style


def hp(s):
    return hpfilter(s, 1600)[0]


def correlaciones():
    niveles = series_eeuu(por_persona=False)
    estilos = {"y": S1, "c": S2, "i": S3, "l": S4, "prod": S1}
    fig, axes = plt.subplots(2, 3, figsize=LAMINA["ancha"], sharey="row")
    for j, (nombre, transformar) in enumerate(
        [
            ("HP", hp),
            ("Hamilton", hamilton_cycle),
            ("Δ log", lambda x: x.diff()),
        ]
    ):
        d = niveles.apply(transformar).dropna()
        ax, bx = axes[:, j]
        for x in ["y", "c", "i", "l"]:
            ax.plot(range(1, 13), [d[x].autocorr(k) for k in range(1, 13)], label=x, **estilos[x])
        for x in ["c", "i", "l", "prod"]:
            bx.plot(
                range(-6, 7),
                [d[x].shift(-k).corr(d.y) for k in range(-6, 7)],
                label=x if x != "prod" else "prod.",
                **estilos[x],
            )
        ax.set_title(nombre, fontsize=9)
        ax.set_xticks([1, 4, 8, 12])
        bx.set_xticks([-6, -3, 0, 3, 6])
        ax.set_xlabel("Rezago (trimestres)" if j == 1 else "", fontsize=8)
        bx.set_xlabel("$k$ en trimestres (− antecede al PIB, + sigue al PIB)" if j == 1 else "", fontsize=8)
        for a in [ax, bx]:
            a.tick_params(labelsize=7)
            a.axhline(0, color="0.55", lw=0.6)
        bx.axvline(0, color="0.6", ls=":", lw=0.75)
    fig.subplots_adjust(left=.095, right=.855, top=.91, bottom=.145, hspace=.66, wspace=.19)
    nombres = {"y": "PIB", "c": "Consumo", "i": "Inversión", "l": "Horas", "prod.": "Prod./hora"}
    for ultimo in axes[:, -1]:
        etiquetas_finales_con_guia(ultimo, nombres=nombres, fontsize=7.6)
    axes[0, 0].set_ylabel("Autocorrelación")
    axes[1, 0].set_ylabel(r"$\rho(x_{t+k}, y_t)$", fontsize=9)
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
        base = cols[["A", "H", "S", "Y"]].apply(hp)
        datos = cols.dropna()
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
