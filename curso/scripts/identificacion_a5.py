"""Figuras y cálculos de Slides5. Ejecutar desde MAV con requirements-course.txt."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from statsmodels.tsa.api import VAR
from puremacro.inference.wild_bootstrap import wild_bootstrap_var
from puremacro.lp.jorda import lp_hac
from puremacro.lp.la_lp import la_lp
from puremacro.var.identify.bq import bq_svar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from figuras_curso import _cargar_oecd_gali_fisher, datos_tax14
from notebooks import _nbstyle

DATA = ROOT / "notebooks/data_curso"
OUT = ROOT / "reviews/2026-11-28-slides05"
GRAF = ROOT / "graphs"
ESTILOS = [dict(color="0.09", ls="-"), dict(color="0.35", ls="--"),
           dict(color="0.55", ls=":", lw=1.8), dict(color="0.18", ls="-.")]


def guardar(fig, nombre):
    fig.savefig(GRAF / f"fig_a5_{nombre}.pdf", bbox_inches="tight", pad_inches=.025)
    plt.close(fig)


def comun(datos, columnas):
    """Exige observaciones consecutivas para no unir trimestres separados."""
    d = datos[columnas].dropna()
    if len(d) and not d.index.to_period("Q").equals(
            pd.period_range(d.index[0], d.index[-1], freq="Q")):
        raise ValueError(f"Trimestres ausentes en {columnas}")
    return d


def largo_plazo(datos):
    var = VAR(datos.to_numpy()).fit(4)
    psi = var.long_run_effects()
    P = np.linalg.cholesky(var.sigma_u)
    L = np.linalg.cholesky((psi @ P) @ (psi @ P).T)
    B = np.linalg.solve(psi, L)
    np.testing.assert_allclose(B @ B.T, var.sigma_u, atol=1e-8)
    np.testing.assert_allclose(psi @ B, L, atol=1e-9)
    return var, B, L


def horas(var, B, fila, diferencias, horizonte=20):
    resp = (var.ma_rep(horizonte) @ B)[:, fila, :]
    return np.cumsum(resp, axis=0) if diferencias else resp


def ejes_tiempo(ax, titulo, ylabel="Horas (%)"):
    ax.set_title(titulo, loc="left")
    ax.axhline(0, color="0.63", lw=.7, zorder=0)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Trimestres")
    ax.set_xticks([0, 4, 8, 12, 16, 20])


def eeuu(panel):
    d = comun(panel["USA"].loc["1955":"2007"], ["dprod", "dh", "hl", "dpi"])
    figs = [plt.subplots(1, 2, figsize=(6.05, 2.00), sharey=True, layout="constrained")
            for _ in range(2)]
    filas = []
    for j, (etiqueta, col) in enumerate([("Horas en diferencias", "dh"), ("Horas en niveles", "hl")]):
        dif = col == "dh"
        m, B, _ = largo_plazo(d[["dprod", col]])
        P = np.linalg.cholesky(m.sigma_u)
        # Max-share de la productividad EN NIVELES en el error a 40 trimestres.
        C = (m.ma_rep(39) @ P).cumsum(axis=0)[:, 0, :]
        q = np.linalg.eigh(C.T @ C)[1][:, -1]
        if (m.long_run_effects() @ P @ q)[0] < 0:
            q = -q
        if not m.is_stable():
            raise ValueError("VAR estadounidense inestable")
        ax = figs[0][1][j]
        for k, (metodo, b) in enumerate([("Largo plazo", B[:, [0]]),
                                          ("Max-share", (P @ q)[:, None]),
                                          ("Recursivo", P[:, [0]])]):
            ir = horas(m, b, 1, dif)[:, 0]
            ax.plot(ir, label=metodo, **ESTILOS[k])
            filas.extend(("Galí", etiqueta, metodo, h, val) for h, val in enumerate(ir))
        ejes_tiempo(ax, etiqueta)
        m, B, L = largo_plazo(d[["dpi", "dprod", col]])
        if not m.is_stable():
            raise ValueError("VAR de Fisher inestable")
        B[:, 0] *= -1   # Mejora IST = abaratamiento permanente del equipo.
        ir = horas(m, B, 2, dif)
        ax = figs[1][1][j]
        for k, nombre in enumerate(["Específico", "Neutro"]):
            ax.plot(ir[:, k], label=nombre, **ESTILOS[k])
            filas.extend(("Fisher", etiqueta, nombre, h, val) for h, val in enumerate(ir[:, k]))
        ejes_tiempo(ax, etiqueta)
        if dif:
            geometria(m, B)
            # El VAR incluye diferencias. Para el error de pronóstico del nivel
            # se acumula la respuesta antes de sumar cuadrados entre periodos.
            respuestas_nivel = (m.ma_rep(19) @ B).cumsum(axis=0)
            varianza = (respuestas_nivel ** 2).cumsum(axis=0)
            cuotas = varianza / varianza.sum(axis=2, keepdims=True)
            np.testing.assert_allclose(cuotas.sum(axis=2), 1)
            tabla = [dict(H=h, variable=nombre, especifico=fila[0], neutro=fila[1],
                          otro=fila[2]) for h in [1, 4, 8, 20]
                     for nombre, fila in zip(["Precio", "Productividad", "Horas"], cuotas[h - 1])]
            pd.DataFrame(tabla).to_csv(OUT / "fisher_varianza.csv", index=False, float_format="%.7f")
            print("Fisher, matriz de largo plazo (PERIC, diferencias):", np.round(m.long_run_effects() @ B, 3))
    for nombre, (fig, axes) in zip(["gali_horas", "fisher_horas"], figs):
        axes[1].set_ylabel("")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center",
                   ncol=3, frameon=False)
        guardar(fig, nombre)
    pd.DataFrame(filas, columns=["modelo", "horas", "identificacion", "h", "respuesta"]).to_csv(
        OUT / "horas_eeuu.csv", index=False, float_format="%.7f")


def geometria(var, B):
    """Dos planos de neutralidad y sus ejes en la base ortonormal de Fisher."""
    P = np.linalg.cholesky(var.sigma_u)
    Q = np.linalg.solve(P, B)
    M = var.long_run_effects() @ P
    np.testing.assert_allclose(Q.T @ Q, np.eye(3), atol=1e-10)
    np.testing.assert_allclose([M[0] @ Q[:, 1], M[0] @ Q[:, 2], M[1] @ Q[:, 2]], 0, atol=1e-8)
    i, n, d = np.eye(3)            # Coordenadas en la base (q_I, q_N, q_D).
    normal_x = M[1] @ Q
    linea_x = normal_x[1] * i - normal_x[0] * n
    linea_x /= np.linalg.norm(linea_x)
    # Proyección ortográfica del espacio tridimensional. Las etiquetas se colocan
    # en el papel después de proyectar cada eje, fuera de las caras de los planos.
    azimut, elevacion = np.deg2rad([35, 33])
    camara = np.array([[-np.sin(azimut), np.cos(azimut), 0],
                       [-np.sin(elevacion)*np.cos(azimut), -np.sin(elevacion)*np.sin(azimut),
                        np.cos(elevacion)]])
    fig, ax = plt.subplots(figsize=(3.15, 2.42), layout="constrained")
    for vector, relleno, borde, trazo in [(n, ".89", ".57", "-"), (linea_x, ".78", ".32", "--")]:
        vertices = np.array([-.88*vector-.73*d, .88*vector-.73*d,
                             .88*vector+.73*d, -.88*vector+.73*d]) @ camara.T
        ax.add_patch(Polygon(vertices, facecolor=relleno, alpha=.40, edgecolor="none"))
        ax.plot(*np.vstack([vertices, vertices[0]]).T, color=borde, ls=trazo, lw=.95)
    ax.plot(*np.vstack([camara @ (-.73*d), [0,0]]).T, color=".30", ls=":", lw=1.2)
    for eje, label, offset, alineacion in [
            (i, "Específico", (-6, -3), "right"), (n, "Neutro", (5, -2), "left"),
            (d, "Otro", (0, 7), "center")]:
        punta = camara @ eje
        ax.annotate("", xy=punta, xytext=(0,0),
                    arrowprops=dict(arrowstyle="-|>", lw=1.65, color=".08", shrinkA=0, shrinkB=0))
        ax.annotate(label, xy=punta, xytext=offset, textcoords="offset points",
                    ha=alineacion, va="center", fontsize=9, color=".08",
                    bbox=dict(facecolor="white", edgecolor="none", pad=.5))
    ax.plot(0, 0, "o", ms=2.8, color=".08")
    ax.set(xlim=(-1.43, 1.40), ylim=(-.96, 1.06), aspect="equal")
    ax.set_axis_off()
    fig.legend([Line2D([],[],color=".55"), Line2D([],[],color=".32",ls="--")],
               ["Precio sin efecto permanente", "Productividad sin efecto permanente"],
               loc="outside lower center", frameon=False, fontsize=7)
    guardar(fig, "fisher_3d")


def paises(panel):
    fx = pd.read_csv(DATA / "oecd_fx_lcu_usd_q.csv", parse_dates=["date"]).pivot(
        index="date", columns="code", values="e")
    filas, sensibilidad = [], []
    for cc, d in sorted(panel.items()):
        dg = comun(d.loc["1995":"2019"], ["dprod", "dh", "hl"])
        for col in ["dh", "hl"]:
            muestra = dg[["dprod", col]]
            var, _, _ = largo_plazo(muestra)
            if not var.is_stable():
                filas.append((cc, col, len(muestra), False, np.nan, np.nan, np.nan))
                continue
            b = bq_svar(muestra.to_numpy(), p=4, horizon=0, n_boot=399, ci=.68, seed=540,
                        cumulate=False)
            filas.append((cc, col, len(muestra), True, b.irf_point[0,1,0], b.irf_lower[0,1,0],
                          b.irf_upper[0,1,0]))
        if cc == "USA":
            continue
        cambio = 100 * np.log(fx[cc]).diff()
        df = comun(d.loc["1995":"2019"].join(cambio.rename("de")).join(cambio.shift(1).rename("de1")),
                   ["dpi", "dprod", "dh", "de", "de1"])
        X = df[["de", "de1"]]
        fit = sm.OLS(df.dpi, sm.add_constant(X)).fit()
        # Se conserva el nivel medio del crecimiento del precio en la muestra.
        limpio = df.dpi - (X - X.mean()) @ fit.params[["de", "de1"]]
        for tipo, precio in [("Observado", df.dpi), ("Ajustado", limpio)]:
            sample = df[["dpi", "dprod", "dh"]].assign(dpi=precio)
            var, B, L = largo_plazo(sample)
            if not var.is_stable():
                raise ValueError(f"Fisher inestable en {cc} ({tipo})")
            # Fijar la MISMA unidad de largo plazo bajo las dos especificaciones.
            ir = horas(var, B, 2, True, horizonte=4)
            sensibilidad.append((cc, tipo, len(df), str(df.index[0].date()), str(df.index[-1].date()),
                                 fit.params["de"], fit.params["de1"], fit.rsquared,
                                 -ir[4,0]/L[0,0], ir[0,1]/L[1,1]))
    gal = pd.DataFrame(filas, columns=["pais","horas","n","estable","impacto","p16","p84"])
    fis = pd.DataFrame(sensibilidad, columns=["pais","precio","n","inicio","fin","gamma0","gamma1",
                                              "r2_cambiario","ist_h4","neutro_h0"])
    gal.to_csv(OUT / "gali_paises.csv", index=False, float_format="%.6f")
    fis.to_csv(OUT / "fisher_cambio.csv", index=False, float_format="%.6f")
    fig, ax = plt.subplots(figsize=(5.8,2.48), layout="constrained")
    codigos = gal.query("horas=='dh'").sort_values("impacto").pais.tolist()
    for j,(col,nombre,mk) in enumerate([("dh","Diferencias","o"),("hl","Niveles","s")]):
        df = gal.query("horas==@col").set_index("pais").reindex(codigos)
        y = np.arange(len(df)) + (.14 if j==0 else -.14)
        ax.hlines(y,df.p16,df.p84,colors=ESTILOS[j]["color"],lw=.9,linestyles=ESTILOS[j]["ls"])
        ax.plot(df.impacto,y,marker=mk,ls="none",mfc="white" if j else ".12",
                mec=ESTILOS[j]["color"],ms=3,label=nombre)
    ax.axvline(0,color=".65",lw=.8)
    ax.set_yticks(range(len(codigos)),codigos,fontsize=7)
    ax.set_xlabel("Respuesta de impacto de las horas por persona (%)")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,1.15),ncol=2,frameon=False)
    guardar(fig,"gali_paises")
    fig, axes = plt.subplots(1,2,figsize=(6.1,2.48),sharey=True,layout="constrained")
    for ax,var,titulo in zip(axes,["ist_h4","neutro_h0"],["Específico, a un año","Neutro, en impacto"]):
        pivot=fis.pivot(index="pais",columns="precio",values=var)
        y=np.arange(len(pivot))
        ax.hlines(y,pivot.Observado,pivot.Ajustado,color=".65",lw=1.2)
        ax.plot(pivot.Observado,y,"o",color=".16",ms=3.6,label="Precio observado")
        ax.plot(pivot.Ajustado,y,"s",mfc="white",mec=".3",ms=3.5,label="Ajustado por cambio")
        ax.axvline(0,color=".65",lw=.8)
        ax.set_yticks(y, pivot.index,fontsize=7)
        ax.set_title(titulo,loc="left")
        ax.set_xlabel("Horas por persona (%)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside upper center",ncol=2,frameon=False)
    guardar(fig,"fisher_cambio")


def monetaria():
    df = pd.read_csv(DATA / "a5_gk2015_eeuu.csv", index_col="date", parse_dates=True)
    base = df[["gs1","logcpi","logip","ebp"]].copy()
    base[["logcpi","logip"]] *= 100
    m = VAR(base.to_numpy()).fit(12)
    u = pd.DataFrame(m.resid,index=base.index[12:],columns=base.columns)
    datos = u.join(df.ff4_tc).loc["1991-01":"2012-06"].dropna()
    assert len(datos)==258 and len(df)==396
    z = datos.ff4_tc - datos.ff4_tc.mean()
    cov = datos[base.columns].T @ z
    b = .25 * cov / cov.gs1
    fs = sm.OLS(datos.gs1, sm.add_constant(datos.ff4_tc)).fit(
        cov_type="HAC", cov_kwds={"maxlags":3,"use_correction":False})
    respuesta = pd.DataFrame(m.ma_rep(36) @ b.to_numpy(),columns=base.columns)
    respuesta.index.name="mes"
    respuesta.to_csv(OUT / "gk_respuestas.csv",float_format="%.8f")
    print("GK F HAC(3):",fs.tvalues.ff4_tc**2,"h0,12,24:",respuesta.loc[[0,12,24]].round(4))
    fig,axes=plt.subplots(1,3,figsize=(6.2,1.85),layout="constrained")
    axes[0].vlines(z.index,0,100*datos.ff4_tc,color=".2",lw=.75)
    axes[0].set_title("Sorpresa FF4",loc="left")
    axes[0].set_ylabel("Puntos base")
    axes[0].set_xticks(pd.to_datetime(["1992","2000","2008"]),["1992","2000","2008"])
    for ax,cols,mult,titu,ylabel in [(axes[1],[("logip","Prod. industrial"),("logcpi","IPC")],1,"Actividad y precios","Respuesta (%)"),
                                      (axes[2],[("gs1","Tasa a un año"),("ebp","Prima excedente\nde bonos")],100,"Mercado de crédito","Puntos base")]:
        for i,(col,label) in enumerate(cols):
            ax.plot(mult*respuesta[col],label=label,**ESTILOS[i])
        ax.set_title(titu,loc="left")
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Meses")
        ax.set_xticks([0,12,24,36])
        ax.legend(frameon=False,fontsize=6.2,loc="best")
    for ax in axes: ax.axhline(0,color=".65",lw=.65,zorder=0)
    guardar(fig,"gk_eeuu")


def incertidumbre():
    fechas = pd.period_range("1995Q1", "2019Q4", freq="Q")
    origenes = fechas[3:-4]
    qna = pd.read_csv(DATA / "qna_gasto.csv", parse_dates=["date"]).query("code == 'USA'")
    qna.index = qna.date.dt.to_period("Q")
    d = pd.DataFrame(index=fechas)
    for nombre, columna in [("PIB", "gdp"), ("Consumo", "cons_hh"), ("Inversión", "inv")]:
        d[nombre] = 100 * np.log(qna[columna] / qna[columna + "_defl"])
    for nombre, columna in [("Horas", "HOANBS"), ("Empleo", "CE16OV"), ("VIX", "VIXCLS")]:
        fuente = pd.read_csv(DATA / f"{columna}.csv", index_col=0, parse_dates=True)[columna]
        media = pd.to_numeric(fuente, errors="raise").groupby(fuente.index.to_period("Q")).mean()
        d[nombre] = media if nombre == "VIX" else 100 * np.log(media)
    if d.isna().any().any():
        raise ValueError("La proyección del VIX requiere series trimestrales completas.")
    regresores = d[["VIX"]].join(d[["PIB", "Inversión"]].diff())
    controles = pd.concat([regresores.shift(k).add_suffix(f"_L{k}") for k in [1, 2]], axis=1)
    shock = sm.OLS(d.loc[origenes, "VIX"], sm.add_constant(controles.loc[origenes])).fit().resid
    muestra = d.join(controles)
    muestra["sorpresa"] = shock / shock.std(ddof=1)
    variables = ["PIB", "Consumo", "Inversión", "Horas", "Empleo"]
    resultados = []
    for variable in variables:
        lp = lp_hac(muestra, y=variable, x="sorpresa", controls=list(controles),
                    n_lags=0, horizons=[0, 4], alpha=.10)
        resultados.append(lp[["h", "beta", "lo", "hi"]].assign(variable=variable, n=len(origenes)))
    tabla = pd.concat(resultados, ignore_index=True)
    tabla.to_csv(OUT / "incertidumbre_vix.csv", index=False, float_format="%.7f")
    fig, ax = plt.subplots(figsize=(5.75, 1.92), layout="constrained")
    for h, offset, label, marca, relleno in [(0, .14, "Impacto", "o", ".12"),
                                             (4, -.14, "Cuatro trimestres", "s", "white")]:
        estimacion = tabla.loc[tabla.h.eq(h)].set_index("variable").loc[variables]
        y = -np.arange(len(variables)) + offset
        ax.hlines(y, estimacion.lo, estimacion.hi, colors=".34",
                  lw=1.05, linestyles="-" if h == 0 else "--")
        ax.plot(estimacion.beta, y, marker=marca, ls="none", mfc=relleno, mec=".17", ms=4,
                label=label)
    ax.axvline(0, color=".62", lw=.8, zorder=0)
    ax.set_yticks(-np.arange(len(variables)), variables)
    ax.set_xlabel("Cambio del nivel respecto al trimestre anterior a la sorpresa (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(.5,1.23), ncol=2, frameon=False)
    guardar(fig, "incertidumbre_vix")


def impuestos():
    d, escala = datos_tax14()
    h = np.arange(17)
    curvas = []
    bandas = []
    for th in [2.08,3.13]:
        x = d[["tau","g","y"]].copy()
        x["tau"] -= th*x.y
        def impacto_normalizado(A, sigma, residuos):
            B = np.linalg.cholesky(sigma)
            B[:, 0] *= escala / (B[0, 0] + th * B[2, 0])
            return B
        punto, inf, sup = wild_bootstrap_var(x.to_numpy(), p=4, horizon=16,
            impact_fn=impacto_normalizado, n_boot=499, ci=.90, seed=2026)
        curvas.append(punto[2,0,:])
        bandas.append((inf[2,0,:],sup[2,0,:]))
    lp=la_lp(d,y="y",x="rr",horizons=h,n_lags=4,extra_lags=1,alpha=.10)
    curvas.append(lp.beta.to_numpy())
    bandas.append((lp.lo.to_numpy(),lp.hi.to_numpy()))
    fig,axes=plt.subplots(1,3,sharey=True,figsize=(6.15,1.78),layout="constrained")
    for ax,y,(inf,sup),titulo in zip(axes,curvas,bandas,[r"Institucional, $\theta=2.08$",r"Institucional, $\theta=3.13$","Leyes narrativas + LP"]):
        ax.fill_between(h,inf,sup,color=".87",lw=0)
        ax.axhline(0,color=".6",lw=.7)
        ax.plot(h,y,color=".13",lw=1.5)
        ax.plot([0,8,12],y[[0,8,12]],"o",mfc="white",mec=".18",ms=3.3)
        ax.set_xticks([0,4,8,12,16])
        ax.set_xlabel("Trimestres")
        ax.set_title(titulo,loc="left",fontsize=8)
    axes[0].set_ylabel("PIB real (%)")
    guardar(fig,"impuestos")
    tabla = pd.DataFrame({"h": h})
    for nombre, punto, (inf, sup) in zip(["BP", "MR_elasticidad", "RR"], curvas, bandas):
        tabla[nombre] = punto
        tabla[nombre + "_p05"] = inf
        tabla[nombre + "_p95"] = sup
    tabla.to_csv(OUT / "impuestos.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    _nbstyle.apply_style("papel", perfil="lamina")
    panel = _cargar_oecd_gali_fisher()
    eeuu(panel)
    monetaria()
    impuestos()
    paises(panel)
    incertidumbre()
