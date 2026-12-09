"""Momentos, descomposición HP e impulsos del Mazo 4. Ejecutar desde la raíz con -m."""

import argparse
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import solve, toeplitz

from figuras_curso import LAMINA, S1, S2, guardar, setup_style
from puremacro.dsge import load_mod
from scripts.ciclos_rbc_a4 import (
    DATA, ROOT, _solve_rbc_klein, anclas_monetarias, comparar_extensiones_monetarias,
    hamilton_cycle, peso_dinero, series_eeuu,
)
from scripts.evidencia_rbc_a4 import correlaciones, hp
from scripts.experimentos_rbc_a4 import FISCO, SD, TEC, respuestas

OUT = ROOT / "reviews" / "2026-11-29-slides04-tarde"
OBS = ["y", "c", "i", "l", "pi", "i_nom"]
CHOQUES = ["e_a", "e_q", "e_tau", "e_g", "e_zeta", "e_theta", "e_m"]
ESCALAS = .20 * np.r_[SD, .01, .01, .005]
PAISES = {
    "DEU": "Alemania", "AUS": "Australia", "AUT": "Austria", "BEL": "Bélgica",
    "BGR": "Bulgaria", "CAN": "Canadá", "KOR": "Corea del Sur", "HRV": "Croacia",
    "DNK": "Dinamarca", "SVK": "Eslovaquia", "SVN": "Eslovenia", "ESP": "España",
    "USA": "Estados Unidos", "EST": "Estonia", "FIN": "Finlandia", "FRA": "Francia",
    "GRC": "Grecia", "HUN": "Hungría", "IRL": "Irlanda", "ITA": "Italia",
    "JPN": "Japón", "LVA": "Letonia", "LTU": "Lituania", "LUX": "Luxemburgo",
    "NOR": "Noruega", "NZL": "Nueva Zelanda", "NLD": "Países Bajos", "POL": "Polonia",
    "PRT": "Portugal", "GBR": "Reino Unido", "CZE": "República Checa", "SWE": "Suecia",
    "CHE": "Suiza",
}


def tablas_del_mazo(tablas, actualizar):
    """Comprueba las filas editables del .tex. --actualizar-tablas sustituye sólo esas filas."""
    fuente = ROOT / "Slides04mav.tex"
    anterior = fuente.read_text()
    texto = anterior
    for nombre, filas in tablas.items():
        inicio, fin = f"% a4-datos {nombre}\n", "% fin a4-datos"
        cuerpo = "".join(" & ".join(fila) + r" \\" + "\n" for fila in filas)
        texto, n = re.subn(re.escape(inicio) + ".*?" + re.escape(fin),
                           lambda _: inicio + cuerpo + fin, texto, flags=re.S)
        if n != 1:
            raise ValueError(f"Se esperaba una sola tabla {nombre} en {fuente.name}.")
    if texto != anterior:
        if not actualizar:
            raise ValueError("Cambian las tablas. Revisar los CSV o usar --actualizar-tablas.")
        fuente.write_text(texto)


def agregados():
    niveles = series_eeuu(por_persona=False)
    # Empleo y jornada del mismo sector empresarial no agrícola que las horas (H = E·h).
    # La jornada implícita reproduce el índice PRS85006023 salvo redondeo.
    jornada = pd.read_csv(DATA / "PRS85006023.csv", index_col=0, parse_dates=[0]).PRS85006023
    np.testing.assert_allclose(niveles.h_ena.diff().iloc[1:],
                               np.log(jornada).diff().reindex(niveles.index).iloc[1:], atol=5e-5)
    resultados = {}
    for etiqueta, filtro in [("HP", hp), ("Hamilton", hamilton_cycle), ("dlog", lambda x: x.diff())]:
        x = niveles.apply(filtro).dropna()
        sy = x.y.std()
        for v in ["y", "c", "i", "l", "e_ena", "h_ena"]:
            resultados[etiqueta, v] = (len(x), 100*sy if v == "y" else x[v].std()/sy, x[v].corr(x.y))
        resultados[etiqueta, "rho1_y"] = (len(x), x.y.autocorr(), np.nan)
        resultados[etiqueta, "rho_prod_l"] = (len(x), x["prod"].corr(x.l), np.nan)
    df = pd.DataFrame.from_dict(resultados, orient="index", columns=["n", "momento", "correlacion"])
    df.index = pd.MultiIndex.from_tuples(df.index, names=["filtro", "serie"])
    df.to_csv(OUT / "momentos_pib_agregado.csv")
    nombres = ["PIB real agregado ($\\sigma_y$ en \\%)", "Consumo real", "Inversión real",
               "Horas trabajadas", "Empleo", "Horas por ocupado"]
    cuerpo = []
    for v, nombre in zip(["y", "c", "i", "l", "e_ena", "h_ena"], nombres):
        valores = [f"{n:.3f}" for f in ["HP", "Hamilton", "dlog"] for n in resultados[f, v][1:]]
        cuerpo.append([nombre, *valores])
    for v, lab in [("rho1_y", r"\midrule $\rho_1(y)$"), ("rho_prod_l", r"$\rho(\mathrm{productividad},l)$")]:
        cuerpo.append([lab, *[r"\multicolumn{2}{c}{$" + f"{resultados[f,v][1]:.3f}" + "$}"
                              for f in ["HP", "Hamilton", "dlog"]]])
    correlaciones()
    return {"agregados": cuerpo}


def observables_eeuu():
    cantidades = 100 * series_eeuu()[OBS[:4]]
    def trimestre(nombre):
        d = pd.read_csv(DATA / f"{nombre}.csv", index_col=0, parse_dates=True)
        return d[nombre].resample("QS").mean()
    d = cantidades.assign(pi=100 * trimestre("CPIAUCSL").pct_change(fill_method=None),
                          i_nom=trimestre("FEDFUNDS") / 4).loc["1984":"2019", OBS]
    assert len(d) == 144 and d.notna().all().all()
    return d


def matriz_hp(n):
    identidad = np.eye(n)
    diferencias = np.diff(identidad, n=2, axis=0)
    return identidad - solve(identidad + 1600 * diferencias.T @ diferencias, identidad, assume_a="pos")


def covarianza_hp(irf, filtro):
    """E[covarianza muestral HP] de un solo choque en una ventana estacionaria finita."""
    n = len(filtro)
    pesos = filtro.T @ filtro / (n-1)
    cov = np.trace(pesos) * (irf.T @ irf)
    gammas_y = [irf[:, 0] @ irf[:, 0]]
    for k in range(1, n):
        gamma = irf[k:].T @ irf[:-k]
        cov += np.trace(pesos, offset=k) * (gamma + gamma.T)
        gammas_y.append(gamma[0, 0])
    cov_y = filtro @ toeplitz(gammas_y) @ filtro.T
    return cov, cov_y


def autocorr_agrupada(cov_y):
    """Pearson a un rezago, centrando por separado ambos segmentos de cada ventana."""
    def producto(bloque):
        return np.trace(bloque) - np.sum(bloque) / len(bloque)
    return producto(cov_y[1:, :-1]) / np.sqrt(producto(cov_y[1:, 1:]) * producto(cov_y[:-1, :-1]))


def monetarios():
    datos = observables_eeuu()
    filtro = matriz_hp(len(datos))
    ciclos = datos.apply(hp)
    np.testing.assert_allclose(filtro @ datos, ciclos, atol=1e-8)
    res, cuotas = {}, []

    def guardar_momentos(nombre, cov, rho1):
        sd = np.sqrt(np.diag(cov))
        corr = cov / np.outer(sd, sd)
        momentos = [sd[0], *(sd[1:4]/sd[0]), *corr[0, 1:4], rho1]
        if len(sd) == len(OBS):
            momentos.extend([*sd[4:], *corr[0, 4:], corr[4, 5]])
        else:
            momentos.extend([np.nan] * 5)  # El RBC real carece de inflación y tasa nominal.
        res[nombre] = momentos

    guardar_momentos("EE.UU.", ciclos.cov().to_numpy(), ciclos.y.autocorr())
    # Respuestas reales en orden y,c,l,i a innovaciones unitarias de a,q,tau,g.
    sol, ss = _solve_rbc_klein(**TEC, **FISCO)
    impulsos = 100 * respuestas(sol, ss, h=900)[:, [0, 1, 3, 2], :] * SD
    assert np.max(abs(impulsos[-1])) < 1e-7
    covs = [covarianza_hp(irf, filtro) for irf in impulsos.transpose(2, 0, 1)]
    cov_real, cov_y_real = (sum(grupo) for grupo in zip(*covs))
    guardar_momentos("RBC multichoque", cov_real, autocorr_agrupada(cov_y_real))
    for nombre, archivo, extra in [("MIU", "miu", {}), ("CIA C", "cia", {}), ("CIA C+I", "cia", {"cash_i": 1})]:
        p = dict(taubar=.25, gshare=.15, rho_a=.6573, rho_q=.8685, **anclas_monetarias(), **extra)
        if archivo == "miu":
            p["omega_c"] = peso_dinero(-1, p)
        mod = load_mod(ROOT / "modelos" / f"a4_rbc_{archivo}.mod", params=p)
        unidades = np.array([100 / mod.steady_state[v] if v in OBS[:4] else 100 for v in OBS])
        componentes, covs_y = [], []
        for sh, sd in zip(CHOQUES, ESCALAS):
            irf = mod.irf(sh, size=sd, horizon=900)[OBS].to_numpy() * unidades
            assert np.max(abs(irf[-1])) < 1e-7
            cov, cov_y = covarianza_hp(irf, filtro)
            componentes.append(cov)
            covs_y.append(cov_y)
        total = np.sum(componentes, axis=0)
        guardar_momentos(nombre, total, autocorr_agrupada(np.sum(covs_y, axis=0)))
        fraccion = 100 * np.diagonal(componentes, axis1=1, axis2=2) / np.diag(total)
        np.testing.assert_allclose(fraccion.sum(axis=0), 100, atol=1e-9)
        if archivo == "miu":
            np.testing.assert_allclose(fraccion[-1, :4], 0, atol=1e-12)
        for v, fila in zip(OBS, fraccion.T):
            cuotas.append([nombre, v, *fila])
    nombres = ["sd_y", "sd_c/sd_y", "sd_i/sd_y", "sd_l/sd_y", "corr_cy", "corr_iy", "corr_ly",
               "rho1_y", "sd_pi", "sd_R", "corr_pi_y", "corr_R_y", "corr_pi_R"]
    df = pd.DataFrame.from_dict(res, orient="index", columns=nombres)
    df.to_csv(OUT / "momentos_datos_y_modelos.csv", index_label="economia")
    cols_tex = [r"$\sigma_y$ (\%)", r"$\sigma_c/\sigma_y$", r"$\sigma_i/\sigma_y$", r"$\sigma_l/\sigma_y$",
                r"$\rho(c,y)$", r"$\rho(i,y)$", r"$\rho(l,y)$", r"$\rho_1(y)$",
                r"$\sigma_{\pi}$ (pp trimestrales)", r"$\sigma_R$ (pp trimestrales)",
                r"$\rho(\pi,y)$", r"$\rho(R,y)$", r"$\rho(\pi,R)$"]
    tabla = []
    for k, lab in zip(nombres, cols_tex):
        valores = df[k] if k in nombres[:8] else df[k].drop("RBC multichoque")
        tabla.append([lab, *["$" + f"{x:.2f}" + "$" for x in valores]])
    partes = pd.DataFrame(cuotas, columns=["economia", "variable", *CHOQUES]).set_index(["economia", "variable"])
    partes.to_csv(OUT / "descomposicion_hp.csv")
    cuerpo = []
    for (reg, var), etiqueta in [(("CIA C", v), n) for v, n in zip(OBS, ["PIB", "Consumo", "Inversión",
                                     "Horas", "Inflación", "Tasa nominal"])] + [
                                     (("MIU", "y"), r"\midrule PIB, MIU"), (("CIA C+I", "y"), "PIB, CIA C+I")]:
        cuerpo.append([etiqueta, *[r"$<0.1$" if 1e-10 < x < .05 else f"{x:.1f}"
                                   for x in partes.loc[(reg, var)]]])
    return {"cantidades": tabla[:8], "precios": tabla[8:], "descomposicion": cuerpo}


def impulsos():
    exp = comparar_extensiones_monetarias(horizon=20)
    referencia = ROOT / "reviews/2026-11-28-slides05/gk_respuestas.csv"
    if not referencia.exists():
        referencia = ROOT / "outputs/slides5/gk_respuestas.csv"
    df = pd.read_csv(referencia)
    irfs = exp["irfs_em_1pct"]
    fig, axes = plt.subplots(1, 3, figsize=LAMINA["ancha_baja"])
    fig.subplots_adjust(left=.082, right=.98, bottom=.25, top=.84, wspace=.43)
    for ax, v, titulo in zip(axes, ["y", "pi", "i_nom"], ["PIB (%)", "Inflación (pp)", "Tasa nominal (pp)"]):
        ax.axhline(0, color=".70", lw=.6)
        for mod, estilo in [("miu_separable", S1), ("cia_persistente", S2)]:
            ax.plot(exp["horizon"], irfs[mod][v], **estilo)
        ax.set(title=titulo, xticks=[0, 4, 12, 20], xlim=(-.4,20))
    axes[0].annotate("MIU", (1,0), xytext=(0,3), textcoords="offset points")
    axes[0].annotate("CIA", (2,irfs["cia_persistente"]["y"][2]),
                     xytext=(5,-8), textcoords="offset points")
    axes[1].set_xlabel("Trimestres desde la expansión")
    guardar(fig, "fig_a4_irf_dinero_modelo.pdf")

    fig, axes = plt.subplots(1, 3, figsize=LAMINA["ancha_baja"])
    fig.subplots_adjust(left=.082, right=.98, bottom=.25, top=.78, wspace=.43)
    for ax, v, titulo, escala in zip(axes, ["gs1", "ebp", "logip"],
            ["Tasa a un año\n(puntos base)", "Prima excedente de\nbonos (puntos base)",
             "Producción\nindustrial (%)"], [100, 100, 1]):
        ax.axhline(0, color=".70", lw=.6)
        ax.plot(df.mes, escala*df[v], **S1)
        ax.set(title=titulo, xticks=[0, 12, 24, 36], xlim=(-.6,36))
    axes[1].set_xlabel("Meses desde el anuncio")
    guardar(fig, "fig_a4_irf_tasa_datos.pdf")
    pd.concat({m: pd.DataFrame({k: d[k] for k in ["y","pi","i_nom"]}, index=exp["horizon"])
               for m,d in irfs.items() if m in ["miu_separable", "cia_persistente"]},
              names=["economia","trimestre"]).to_csv(OUT / "irf_crecimiento_monetario.csv")


def paises():
    d = pd.read_csv(DATA / "wedges_bca_slim.csv", parse_dates=["date"])
    assert set(d.code) == set(PAISES)
    # Sin horas privadas de las cuentas trimestrales, las horas por ocupado vienen de
    # otra fuente (scripts/horas_por_ocupado_a4.py). Sin horas en la serie usada no hay
    # eficiencia ni trabajo: Nueva Zelanda (serie de la OCDE desde 2009) queda vacía (---).
    amplio = pd.read_csv(DATA / "wedges_panel_BGP_clean_nu2.csv", usecols=["code","use_privH"])
    cobertura = amplio.groupby("code").use_privH
    assert cobertura.nunique().eq(1).all()
    horas = cobertura.first()
    d = d.set_index(["code", d.date.dt.year, d.date.dt.quarter])[["cunaA", "cunaL", "cunaX"]]
    d.index.names = ["code", "year", "q"]
    filas_paises = []
    for code, pais in PAISES.items():
        fila = [code, pais, int(horas[code] == 0)]
        for base, fin in [(2006, 2009), (2019, 2020)]:
            cambios = d.xs((code, fin), level=("code", "year")) - d.xs((code, base), level=("code", "year"))
            n = cambios.count()
            assert n.iloc[:2].isin([0, 4]).all() and n.cunaX >= 2
            fila.extend([*cambios.mean().where(n > 0), n.cunaX])
        filas_paises.append(fila)
    cols = ["code", "pais", "horas_otra_fuente", "A_09","L_09","X_09","nX_09",
            "A_20","L_20","X_20","nX_20"]
    df = pd.DataFrame(filas_paises, columns=cols)
    df.to_csv(OUT / "cunas_dos_crisis_33_paises.csv", index=False)
    tablas = {}
    for j in range(3):
        cuerpo = []
        for r in df.iloc[11*j:11*(j+1)].itertuples():
            nums = ["---" if np.isnan(x) else "$" + f"{0. if abs(x)<.05 else x:.1f}" + "$"
                    for x in [r.A_09,r.L_09,r.X_09,r.A_20,r.L_20,r.X_20]]
            nombre = r.pais + (r"\textsuperscript{*}" if r.horas_otra_fuente else "")
            cuerpo.append([nombre, *nums])
        tablas[f"paises_{j+1}"] = cuerpo
    return tablas


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actualizar-tablas", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    setup_style()
    tablas = {**agregados(), **monetarios(), **paises()}
    impulsos()
    if (ROOT / "Slides04mav.tex").is_file() or args.actualizar_tablas:
        tablas_del_mazo(tablas, args.actualizar_tablas)
    else:
        # El paquete público distribuye el PDF y sus cuadros de referencia.
        for nombre in ("momentos_pib_agregado", "momentos_datos_y_modelos", "descomposicion_hp",
                       "irf_crecimiento_monetario", "cunas_dos_crisis_33_paises"):
            referencia = ROOT / "outputs/slides4" / f"{nombre}.csv"
            pd.testing.assert_frame_equal(pd.read_csv(OUT / f"{nombre}.csv"),
                                          pd.read_csv(referencia), rtol=1e-7, atol=1e-9)
