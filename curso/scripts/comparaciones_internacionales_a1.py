"""Reproducir las comparaciones del Mazo 1 con datos congelados: python -m scripts.comparaciones_internacionales_a1."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import fsolve

from figuras_curso import LAMINA, guardar, setup_style
from scripts.momentos_soe_b1 import EMERGENTES, momentos_paises
from scripts.momentos_trabajo_b1 import margenes

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "notebooks" / "data_curso"
OUT = ROOT / "reviews" / "2026-12-02-slides1-5" / "datos1"


def capital():
    """K del fin del año; K0 justo antes del primer flujo. Unidades en miles de millones."""

    def anual(code, quarterly=False):
        s = pd.read_csv(DATA / f"{code}.csv", index_col=0, parse_dates=[0])[
            code
        ].dropna()
        g = s.groupby(s.index.year)
        return g.mean()[g.count() == (4 if quarterly else 1)]

    d = pd.DataFrame({c: anual(c, True) for c in ["GPDIC1", "GPDI", "GDPC1"]})
    d["GDPA"] = anual("GDPA")
    d["Kbea"] = anual("K1PTOTL1ES000") / 1000
    d["dep"] = anual("M1PTOTL1ES000") / 1000 / (d.GPDI / d.GPDIC1)
    d = d.dropna()
    y, inv = d.GDPC1.to_numpy(), d.GPDIC1.to_numpy()
    win = (d.index >= 1960) & (d.index <= 2000)

    def inventario(k0, delta):
        k = [k0]
        for i in inv:
            k.append((1 - delta) * k[-1] + i)
        return np.asarray(k)

    def residuos(params):
        k0_y, delta = params
        k_lag = inventario(k0_y * y[0], delta)[:-1]
        ky = (k_lag / y)[win].mean()
        return [delta * ky - (d.dep / d.GDPC1)[win].mean(), k0_y - ky]

    solucion, info, estado, mensaje = fsolve(residuos, [1.4, 0.06], xtol=1e-11, full_output=True)
    if estado != 1 or np.max(np.abs(info["fvec"])) >= 1e-10:
        raise RuntimeError(mensaje)
    k0_y, delta = solucion
    g = (inv[-1] / inv[0]) ** (1 / (len(inv) - 1)) - 1
    d["Hall"] = inventario(inv[0] / (g + delta), delta)[1:] / y
    d["Kehoe"] = inventario(k0_y * y[0], delta)[1:] / y
    d["BEA"] = d.Kbea / d.GDPA
    d.to_csv(OUT / "capital.csv", index_label="año")
    print(
        "K/Y",
        d.index[[0, -1]].tolist(),
        d[["Hall", "Kehoe", "BEA"]].iloc[[0, -1]],
        "delta",
        delta,
        "k0/y1",
        k0_y,
        "BEA min/max",
        d.BEA.min(),
        d.BEA.max(),
        "momentos",
        residuos(solucion),
    )
    fig, ax = plt.subplots(figsize=LAMINA["ancha_baja"], layout="constrained")
    for c, style in [("BEA", "-"), ("Hall", "--"), ("Kehoe", ":")]:
        ax.plot(d.index, d[c], style, color="black", label=c)
    ax.set(ylabel="Capital / PIB (años)", xlabel="Año", ylim=(0.72, 2.7))
    for c, year, offset in [("Hall", 1950, -10), ("Kehoe", 1951, 5), ("BEA", 1962, 7)]:
        ax.annotate(
            c, (year, d.loc[year, c]), xytext=(0, offset), textcoords="offset points"
        )
    guardar(fig, "fig_ky_nipa3.pdf")


def participacion_laboral():
    keys = ["code", "date"]
    raw = pd.read_csv(DATA / "qna_renta.csv", usecols=keys + ["comp_emp"])
    raw = raw.merge(
        pd.read_csv(DATA / "qna_produccion.csv", usecols=keys + ["va_total"]), on=keys
    )
    raw = raw.merge(
        pd.read_csv(
            DATA / "qna_mercado_laboral.csv",
            usecols=keys + ["emp", "emp_employees", "emp_selfemp"],
        ),
        on=keys,
    )
    raw = raw[raw.date.between("1995", "2019-12-31")].dropna()
    raw["bruta"] = 100 * raw.comp_emp / raw.va_total
    raw["ajustada"] = raw.bruta * raw.emp / raw.emp_employees
    raw["cuenta"] = 100 * raw.emp_selfemp / raw.emp
    country = raw.groupby("code")[["bruta", "ajustada", "cuenta"]].mean()
    country["n"] = raw.groupby("code").size()
    country.query("n >= 40").to_csv(OUT / "gollin.csv")

    pwt = pd.read_csv(DATA / "t01_pwt110_labor.csv.gz")
    pwt = pwt.query("year == 2019 and i_comp_sh == 1 and i_labsh2 == 1 and i_labsh != 2")
    pwt.dropna(subset=["comp_sh", "labsh"]).set_index("code")[
        ["comp_sh", "labsh", "i_labsh"]
    ].to_csv(OUT / "participacion_laboral.csv")
    grafica_participacion_anual()


def grafica_participacion_anual():
    from scripts.contrastes_empiricos_a1 import participacion_anual

    d = participacion_anual()
    fig, (a, b) = plt.subplots(1, 2, figsize=LAMINA["ancha"], layout="constrained")
    a.plot([0, 100], [0, 100], color=".55", ls=":", lw=0.9)
    a.scatter(d.reparto_mixto, d.salario_imputado, s=14, facecolors=".75", edgecolors=".3", lw=.5)
    for cc, offset in [("MEX", (3, 4)), ("USA", (3, -8)), ("COL", (3, -2)), ("IRL", (-5, -8))]:
        row = d.loc[cc]
        a.annotate(cc, (row.reparto_mixto, row.salario_imputado), offset,
                   textcoords="offset points", fontsize=6.5)
    limites = [5 * np.floor(d[["reparto_mixto", "salario_imputado"]].min().min() / 5) - 1,
               5 * np.ceil(d[["reparto_mixto", "salario_imputado"]].max().max() / 5) + 1]
    a.set(xlim=limites, ylim=limites, xlabel="Reparto de ingreso mixto (%)",
          ylabel="Salario imputado (%)", title=f"A. Dos ajustes, {len(d)} economías")
    foco = d.loc["MEX COL KOR USA DEU FRA ITA GRC".split()].sort_values("sin_ajuste")
    y = np.arange(len(foco))
    for var, marca, color, label in [("sin_ajuste", "o", "white", "Asalariados"),
                                      ("reparto_mixto", "D", ".55", "Ingreso mixto"),
                                      ("salario_imputado", "^", ".1", "Salario imputado")]:
        b.scatter(foco[var], y, s=20, c=color, edgecolors=".15", lw=.7, marker=marca, label=label)
    b.set_yticks(y, foco.index, fontsize=7)
    b.set(xlabel="% del ingreso factorial bruto", title="B. Tres medidas por país")
    guardar(fig, "fig_a1_participacion_ajustada.pdf")


def momentos():
    d = momentos_paises()
    d.to_csv(OUT / "gasto.csv", index=False)
    fig, axs = plt.subplots(1, 4, figsize=LAMINA["ancha_baja"], layout="constrained")
    for a, (key, title) in zip(
        axs,
        [
            ("sy", "σ(y), %"),
            ("sc_sy", "σ(c)/σ(y)"),
            ("stb", "σ(TB/Y), pp"),
            ("rho", "corr(TB/Y, y)"),
        ],
    ):
        for idx, (em, g) in enumerate(d.groupby("em", sort=True)):
            v = g[key].sort_values().to_numpy()
            jitter = np.tile(
                np.array([0.0, 0.12, -0.12, 0.06, -0.06]), len(v) // 5 + 1
            )[: len(v)]
            a.scatter(idx + jitter, v, s=9, c=".55", alpha=0.75)
            med = np.median(v)
            a.plot([idx - 0.22, idx + 0.22], [med, med], color="black", lw=2)
        a.set_xticks([0, 1], ["Av.", "Em."])
        a.set(xlim=(-0.35, 1.35), title=title)
    guardar(fig, "fig_a1_gasto_paises.pdf")
    m = margenes(2019)
    m["em"] = m.code.isin(EMERGENTES)
    m = m.sort_values(["em", "sh_ext"])
    m.to_csv(OUT / "margenes.csv", index=False)
    grafica_margenes(m)


def grafica_margenes(m):
    # El empleo y la jornada se apilan a la derecha. Una covarianza negativa
    # parte de cero hacia la izquierda. Ambos lados suman 100 con su signo.
    avanzadas = m[~m.em].sort_values("sh_ext")
    emergentes = m[m.em].sort_values("sh_ext")
    mitad = (len(avanzadas) + 1) // 2
    grupos = [(avanzadas.iloc[:mitad], "Avanzadas"), (avanzadas.iloc[mitad:], "Avanzadas (cont.)"),
              (emergentes, "Emergentes")]
    fig, axs = plt.subplots(1, 3, figsize=LAMINA["completa"], sharex=True, layout="constrained")
    for ax, (g, titulo) in zip(axs, grupos):
        y = np.arange(len(g))
        empleo, jornada, cov = [100 * g[k].to_numpy() for k in ["sh_ext", "sh_int", "sh_cov"]]
        ax.barh(y, empleo, color=".18", height=.66, label="Empleo")
        ax.barh(y, jornada, left=empleo, color=".68", height=.66, label="Jornada")
        ax.barh(y, cov, left=np.where(cov < 0, 0, empleo+jornada), color="white",
                hatch="////", edgecolor=".25", lw=.55, height=.66, label="Doble covarianza")
        ax.axvline(0, color=".3", lw=.65)
        ax.axvline(100, color=".35", lw=.75, ls=":")
        ax.set(xlim=(-100, 200), ylim=(mitad-.4, -.8), title=titulo)
        ax.set_xticks([-100, 0, 100, 200])
        ax.set_yticks(y, g.code, fontsize=7.2)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="x", labelsize=7)
    # Etiquetar sobre el ejemplo con segmentos más largos.
    mex = emergentes.reset_index(drop=True)
    pos = mex.index[mex.code == "MEX"][0]
    r = mex.loc[pos]
    for x, label, dx, dy in [(50*r.sh_cov, "Doble covarianza", -8, 42),
                             (50*r.sh_ext, "Empleo", 0, 30),
                             (100*r.sh_ext + 50*r.sh_int, "Jornada", 0, 17)]:
        axs[2].annotate(label, (x, pos+.25), (dx, -dy), textcoords="offset points",
                        ha="center", va="top", fontsize=6.7,
                        bbox=dict(facecolor="white", edgecolor="none", pad=.4),
                        arrowprops=dict(arrowstyle="-", color=".4", lw=.6))
    fig.supxlabel("Contribución a la varianza de las horas totales (%)", fontsize=8)
    guardar(fig, "fig_a1_margenes_paises.pdf")


def beveridge(output_dir=OUT):
    df = pd.read_csv(DATA / "beveridge_uv.csv", parse_dates=["date"])
    # Ventana común y observaciones ininterrumpidas. Tasas en puntos porcentuales.
    idx = pd.date_range("2014-01-01", "2019-10-01", freq="QS")
    filas = []
    fig, axs = plt.subplots(2, 4, figsize=LAMINA["ancha"], layout="constrained")
    foco = "USA DEU FRA ESP NLD SWE GBR POL".split()
    for cc, g in df.groupby("code"):
        q = g.set_index("date").reindex(idx)
        if q[["vrate", "urate"]].isna().any().any():
            continue
        filas.append((cc, len(q), q.urate.std(), q.vrate.std(), q.urate.corr(q.vrate)))
        if cc in foco:
            ax = axs.flat[foco.index(cc)]
            ax.scatter(q.urate, q.vrate, s=13, color=".57", alpha=.72, linewidth=0)
            ax.scatter(
                q.urate.iloc[0],
                q.vrate.iloc[0],
                marker="o",
                facecolor="white",
                edgecolor="black",
                s=18,
                zorder=4,
            )
            ax.scatter(
                q.urate.iloc[-1],
                q.vrate.iloc[-1],
                marker="o",
                color="black",
                s=18,
                zorder=4,
            )
            ax.set_title(cc, fontsize=6.5)
            ax.tick_params(labelsize=6)
    d = pd.DataFrame(filas, columns=["code", "T", "sd_u", "sd_v", "corr_uv"]).set_index(
        "code"
    )
    assert set(foco) <= set(d.index)
    fig.supxlabel("Desempleo, % de la fuerza laboral")
    fig.supylabel("Vacantes (%)")
    d.to_csv(output_dir / "beveridge.csv")
    guardar(fig, "fig_a1_beveridge_paises.pdf")


def inflacion():
    from scripts.contrastes_empiricos_a1 import precios_y_tasas, tabla_inflacion

    tabla_inflacion(*precios_y_tasas()).to_csv(OUT / "inflacion.csv", index=False)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    setup_style()
    capital()
    participacion_laboral()
    momentos()
    beveridge()
    inflacion()
