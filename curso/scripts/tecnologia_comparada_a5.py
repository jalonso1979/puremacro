"""Galí y Fisher en las mismas fechas. Desde MAV, python -m scripts.tecnologia_comparada_a5."""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from scripts.identificacion_a5 import DATA, ROOT, comun, guardar, horas
from figuras_curso import _cargar_oecd_gali_fisher
from matplotlib import pyplot as plt
from notebooks import _nbstyle

OUT = ROOT / "reviews/2026-11-29-slides05"
SHOCKS = ["Tecnológico", "Neutro", "Específico"]
REPLICAS = 499


def raiz_maxima(modelo):
    """Radio espectral de la compañera, incluidos los ceros si los hay."""
    k = modelo.neqs
    n = modelo.k_ar * k
    companera = np.vstack([np.hstack(modelo.coefs), np.eye(n - k, n)])
    return np.max(np.abs(np.linalg.eigvals(companera)))


def respuestas(modelo, dif, horizonte):
    n = modelo.neqs
    psi = modelo.long_run_effects()
    omega = psi @ modelo.sigma_u @ psi.T
    b = np.linalg.solve(psi, np.linalg.cholesky(omega))
    if n == 3:
        b[:, 0] *= -1  # El choque específico reduce el precio de largo plazo.
    irf = horas(modelo, b, n - 1, dif, horizonte)
    return irf[:, [0]] if n == 2 else irf[:, [1, 0]]


def estimar(datos, columna_horas, modelo, horizonte, semilla):
    """Bandas residuales puntuales condicionales a estabilidad y al precio utilizado."""
    columnas = (["dpi"] if modelo == "Fisher" else []) + ["dprod", columna_horas]
    y = datos[columnas].to_numpy()
    var = VAR(y).fit(4)
    radio = raiz_maxima(var)
    choques = SHOCKS[1:] if modelo == "Fisher" else SHOCKS[:1]
    base = dict(modelo=modelo, horas=columna_horas, n=len(y), inicio=datos.index[0].date(),
                fin=datos.index[-1].date(), radio=radio)
    if radio >= 1:
        return [dict(base, choque=s, h=h, replicas_estables=0, respuesta=np.nan,
                     p16=np.nan, p84=np.nan) for h in range(horizonte + 1) for s in choques]
    dif = columna_horas == "dh"
    punto = respuestas(var, dif, horizonte)
    rng = np.random.default_rng(semilla)
    simul = np.empty((REPLICAS, *y.shape))
    simul[:, :4] = y[:4]
    resid = var.resid - var.resid.mean(axis=0)
    sorteos = rng.integers(len(resid), size=(REPLICAS, len(resid)))
    for t in range(4, len(y)):
        simul[:, t] = var.intercept + resid[sorteos[:, t - 4]]
        for k, mat in enumerate(var.coefs, 1):
            simul[:, t] += simul[:, t - k] @ mat.T
    draws = []
    for sim in simul:
        replica = VAR(sim).fit(4)
        if raiz_maxima(replica) < 1:
            draws.append(respuestas(replica, dif, horizonte))
    if len(draws) < REPLICAS / 2:
        raise ValueError(f"Muy pocas réplicas estables en {base}")
    bajo, alto = np.quantile(draws, [.16, .84], axis=0)
    return [dict(base, choque=s, h=h, replicas_estables=len(draws),
                 respuesta=punto[h, j], p16=bajo[h, j], p84=alto[h, j])
            for h in range(horizonte + 1) for j, s in enumerate(choques)]


def diagnosticos(eeuu):
    # Las sumas acumulan 100 Δlog. La constante inicial no afecta los contrastes.
    niveles = eeuu[["dpi", "dprod"]].cumsum().assign(hl=eeuu.hl)
    filas = []
    for nombre, incremento in [("dpi", "dpi"), ("dprod", "dprod"), ("hl", "dh")]:
        for estado in ["nivel", "diferencia"]:
            nivel = estado == "nivel"
            y = niveles[nombre] if nivel else eeuu[incremento]
            det = "ct" if nivel and nombre != "hl" else "c"
            adf = adfuller(y, maxlag=4, regression=det, autolag=None)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", InterpolationWarning)
                kp = kpss(y, regression=det, nlags="auto")
            filas.append(dict(serie=nombre, transformacion=estado, deterministas=det, n=len(y),
                              adf=adf[0], adf_p=adf[1], adf_cv05=adf[4]["5%"],
                              kpss=kp[0], kpss_cv05=kp[3]["5%"], rezagos_kpss=kp[2]))
    pd.DataFrame(filas).to_csv(OUT / "integracion_eeuu.csv", index=False, float_format="%.8g")
    filas = []
    for nombre, cols in [("Galí", ["dprod", "hl"]), ("Fisher", ["dpi", "dprod", "hl"])]:
        for orden, det in [(0, "constante"), (1, "tendencia lineal")]:
            # Algunas versiones de LAPACK devuelven raíces reales con dtype complejo.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Casting complex values to real discards the imaginary part",
                                        category=np.exceptions.ComplexWarning, module=r"statsmodels\.tsa\.vector_ar\.vecm")
                joh = coint_johansen(niveles[cols].to_numpy(), det_order=orden, k_ar_diff=3)
            np.testing.assert_allclose(joh.eig.imag, 0, atol=1e-12)
            for r, (traza, critico) in enumerate(zip(joh.trace_stat, joh.trace_stat_crit_vals[:, 1])):
                filas.append(dict(modelo=nombre, deterministas=det, r=r, traza=traza, cv05=critico))
    pd.DataFrame(filas).to_csv(OUT / "cointegracion_eeuu.csv", index=False, float_format="%.6f")


def grafica_eeuu(filas):
    fig, axes = plt.subplots(1, 3, figsize=(6.0, 2.08), sharey=True, layout="constrained")
    for ax, shock, titulo in zip(axes, SHOCKS, ["Galí · tecnología", "Fisher · neutral", "Fisher · equipo"]):
        for col, lab, tinta, linea in [("dh", "Horas en diferencias", ".10", "-"), ("hl", "Horas en niveles", ".41", "--")]:
            z = filas.query("choque == @shock and horas == @col").sort_values("h")
            ax.fill_between(z.h, z.p16, z.p84, color=tinta, alpha=.09, linewidth=0)
            ax.plot(z.h, z.respuesta, color=tinta, ls=linea, label=lab, lw=1.45)
        ax.axhline(0, color=".60", lw=.65, zorder=0)
        ax.set(title=titulo, xlabel="Trimestres", xticks=[0, 4, 8, 12, 16, 20])
    axes[0].set_ylabel("Horas por persona (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False)
    guardar(fig, "tecnologia_eeuu")


def grafica_paises(filas):
    codigos = filas.query("choque == 'Tecnológico' and horas == 'dh'").sort_values("respuesta").pais
    fig, axes = plt.subplots(1, 3, figsize=(6.15, 2.62), sharey=True, sharex=True, layout="constrained")
    for ax, shock, titulo in zip(axes, SHOCKS, ["Galí · tecnología", "Fisher · neutral", "Fisher · equipo"]):
        for col, lab, offset, mk, cara in [("dh", "Horas en diferencias", .16, "o", ".12"),
                                         ("hl", "Horas en niveles", -.16, "s", "white")]:
            z = filas.query("choque == @shock and horas == @col").set_index("pais").reindex(codigos)
            y = np.arange(len(z)) + offset
            ax.hlines(y, z.p16, z.p84, colors=".36", lw=.7, linestyles="-" if col == "dh" else "--")
            ax.plot(z.respuesta, y, ls="none", marker=mk, ms=2.7, mfc=cara, mec=".18", label=lab)
        ax.set_title(titulo)
        ax.axvline(0, color=".62", lw=.7, zorder=0)
        ax.set_yticks(range(len(codigos)), codigos.tolist(), fontsize=7.1)
    fig.supxlabel("Respuesta de impacto de las horas por persona (%)", fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False)
    guardar(fig, "tecnologia_paises")


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    _nbstyle.apply_style("papel", perfil="lamina")
    panel = _cargar_oecd_gali_fisher()
    cols = ["dpi", "dprod", "dh", "hl"]
    eeuu = comun(panel["USA"].loc["1955":"2007"], cols)
    diagnosticos(eeuu)
    filas = []
    for epoca, d in [("1955–2007", eeuu), ("1955–1981", eeuu.loc[:"1981"]), ("1982–2007", eeuu.loc["1982":])]:
        horizonte = 20 if epoca == "1955–2007" else 0
        for modelo in ["Galí", "Fisher"]:
            for col in ["dh", "hl"]:
                for fila in estimar(d, col, modelo, horizonte, 540):
                    filas.append(dict(periodo=epoca, **fila))
    us = pd.DataFrame(filas)
    us.to_csv(OUT / "horas_eeuu.csv", index=False, float_format="%.7f")
    grafica_eeuu(us[us.periodo == "1955–2007"])

    fx = pd.read_csv(DATA / "oecd_fx_lcu_usd_q.csv", parse_dates=["date"]).pivot(index="date", columns="code", values="e")
    filas = []
    for cc, datos in sorted(panel.items()):
        pais = datos.loc["1995":"2019"].copy()
        if cc == "USA":
            d = comun(pais, cols)
        else:
            cambio = 100 * np.log(fx[cc]).diff()
            d = comun(pais.join(cambio.rename("de")).join(cambio.shift(1).rename("de1")), cols + ["de", "de1"]).copy()
            x = d[["de", "de1"]].to_numpy()
            pendientes = np.linalg.lstsq(x - x.mean(axis=0), d.dpi - d.dpi.mean(), rcond=None)[0]
            d["dpi"] -= (x - x.mean(axis=0)) @ pendientes
        for modelo in ["Galí", "Fisher"]:
            for col in ["dh", "hl"]:
                for fila in estimar(d, col, modelo, 0, 541):
                    filas.append(dict(pais=cc, **fila))
    exterior = pd.DataFrame(filas)
    exterior.to_csv(OUT / "horas_paises.csv", index=False, float_format="%.7f")
    grafica_paises(exterior)


if __name__ == "__main__":
    main()
