"""Contrastes del Mazo 2 sobre el panel congelado y reglas de decisión de la SCB."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from puremacro import dp, dsge, korv_gmm
from scipy.optimize import brentq

from figuras_curso import LAMINA, guardar, setup_style
from . import modelos_crecimiento_a2 as modelos


if (modelos.REPO / "Slides02mav.tex").is_file():
    SALIDA = modelos.REPO / "reviews" / "2026-12-03-slides2" / "datos"
else:
    SALIDA = modelos.REPO / "outputs" / "slides2"


def elasticidades_dos_tareas(pendientes, covarianza, cuota):
    """Elasticidades CES y covarianza delta, condicionadas a la cuota de capital."""
    if not 0 < cuota < 1:
        raise ValueError("La cuota de referencia debe estar entre cero y uno.")
    # Cada fila expresa una elasticidad inversa como función lineal de (b, d).
    pesos = np.array([[-1, -1], [-1, (1 - cuota) / cuota]])
    inversas = pesos @ pendientes
    if np.any(inversas <= 0):
        raise ValueError("Las pendientes no admiten ambas elasticidades CES positivas.")
    elasticidades = 1 / inversas
    gradiente = -pesos / inversas[:, None]**2
    return elasticidades, gradiente @ covarianza @ gradiente.T


def contraste_intangible(salida=SALIDA):
    data = modelos.DATA
    panel = pd.read_csv(data / "korv_panel_klems.csv")
    panel = modelos.alinear_grupos_educativos(panel)
    fit = korv_gmm.fit_korv_pooled(panel)
    fit2 = korv_gmm.fit_korv_pooled_2moments(panel)
    iv = korv_gmm.fit_sigma_su_pooled(panel)
    first = panel.dropna(subset=["dlog_ns_nu"])
    first_stage = smf.ols("dlog_ws_wu ~ dlog_ns_nu + C(code)", data=first).fit(
        cov_type="cluster", cov_kwds={"groups": first.code}
    )
    print(fit, fit2, iv, "Wald primera etapa:", first_stage.tvalues["dlog_ns_nu"] ** 2)

    annual = pd.read_csv(data / "t01_annual.csv.gz")
    assets = ["k_ipp", "k_equip", "k_ipp_defl", "k_equip_defl"]
    obs = annual[annual.variable.isin(assets)].copy()
    obs["year"] = obs.date.str[:4].astype(int)
    stocks = obs.pivot(
        index=["code", "year"], columns="variable", values="value"
    ).dropna()
    stocks = stocks[(stocks > 0).all(axis=1)].sort_index().reset_index()
    stocks["log_ratio"] = np.log(stocks.k_ipp / stocks.k_ipp_defl) - np.log(
        stocks.k_equip / stocks.k_equip_defl
    )
    groups = stocks.groupby("code")
    stocks["dlog_ratio"] = groups.log_ratio.diff().where(groups.year.diff().eq(1))
    sample = panel.merge(
        stocks[["code", "year", "dlog_ratio"]], on=["code", "year"], validate="1:1"
    ).dropna(subset=["dlog_ratio"])
    fe = smf.ols(
        "dlog_ws_wu ~ dlog_ls_lu + dlog_ratio + C(code) + C(year)", sample
    ).fit(cov_type="cluster", cov_kwds={"groups": sample.code})
    print(
        "IPP", len(sample), sample.code.nunique(), sample.year.min(), sample.year.max()
    )
    print(pd.concat([fe.params, fe.bse], axis=1).loc[["dlog_ls_lu", "dlog_ratio"]])
    nombres = ["dlog_ls_lu", "dlog_ratio"]
    pendientes = fe.params.loc[nombres].to_numpy()
    cov = fe.cov_params().loc[nombres, nombres]
    filas = []
    for cuota in (0.25, 1 / 3, 0.5):
        estimaciones, varianza = elasticidades_dos_tareas(pendientes, cov.to_numpy(), cuota)
        diferencia = np.array([1, -1])
        for etiqueta, valor, ee in zip(
            ("entre tareas", "dentro de tarea", "entre menos dentro"),
            (*estimaciones, diferencia @ estimaciones),
            (*np.sqrt(varianza.diagonal()), np.sqrt(diferencia @ varianza @ diferencia)),
        ):
            filas.append(("CES local", etiqueta, cuota, valor, ee, len(sample), sample.code.nunique()))
    for nombre, valor, ee in zip(("b", "d"), pendientes, fe.bse.loc[nombres]):
        filas.append(("MCO con efectos fijos", nombre, None, valor, ee, len(sample), sample.code.nunique()))
    for ajuste in (fit, korv_gmm.fit_korv_pooled(sample)):
        for nombre, valor, ee in (
            ("sigma_su", ajuste.sigma_su, ajuste.se_sigma_su),
            ("sigma_eu", ajuste.sigma_eu, ajuste.se_sigma_eu),
        ):
            filas.append(("GMM tres momentos", nombre, None, valor, ee, ajuste.n_obs, ajuste.n_country))
    salida.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(filas, columns=["metodo", "parametro", "cuota", "estimacion", "ee", "n", "paises"]).to_csv(
        salida / "elasticidades.csv", index=False
    )
    cov.set_axis(["b", "d"]).set_axis(["b", "d"], axis=1).to_csv(salida / "covarianza_bd.csv")


def ejemplos_egm(salida=SALIDA):
    """Un paso interior de EGM con el mismo nodo y la misma conjetura de mañana."""
    alpha, beta, delta, g, gamma = 0.33, 0.97, 0.06, 0.02, 1.0
    k_sig, l_sig = 0.50, 0.50
    # La conjetura de mañana también satisface la condición de trabajo interior.
    salario_sig = (1 - alpha) * (k_sig / l_sig)**alpha
    c_sig = salario_sig * (1 - l_sig) / gamma
    rendimiento = alpha * (l_sig / k_sig)**(1 - alpha) + 1 - delta
    c = (1 + g) * c_sig / (beta * rendimiento)
    recursos = c + (1 + g) * k_sig

    def balance(k, horas):
        return k**alpha * horas**(1 - alpha) + (1 - delta) * k - recursos

    def capital_intratemporal(horas):
        return horas * (gamma * c / ((1 - alpha) * (1 - horas)))**(1 / alpha)

    k_fijo = brentq(lambda k: balance(k, l_sig), 0, recursos / (1 - delta))
    horas = brentq(lambda l: balance(capital_intratemporal(l), l), 0, 1 - 1e-8)
    filas = [
        ("horas fijas", k_fijo, l_sig),
        ("horas endógenas", capital_intratemporal(horas), horas),
    ]
    nodos = pd.DataFrame(filas, columns=["modelo", "k_hoy", "l_hoy"])
    nodos = nodos.assign(c_hoy=c, k_sig=k_sig, c_sig=c_sig, l_sig=l_sig,
                         rendimiento=rendimiento, recursos=recursos)
    salida.mkdir(parents=True, exist_ok=True)
    nodos.to_csv(salida / "nodos_egm.csv", index=False)


def direcciones_capital(salida=SALIDA):
    """Efecto de dos perturbaciones heredadas en el modelo anual de dos capitales."""
    A, B, _, _ = modelos._matrices_dos_capitales(a_s=0.17, a_e=0.16, beta=0.97,
        d_s=0.03, d_e=0.125, gamma=1, g_a=0.006, g_q=0.048, g_n=0.008)
    P = dsge.klein_solve(A, B, n_pre=2).G
    filas = []
    for nombre, estado in (("composición", [1, -P[0, 0] / P[0, 1]]),
                           ("más estructuras", [1, 0])):
        siguiente = P @ estado
        filas.append((nombre, *estado, *siguiente, *(P @ siguiente)))
    salida.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(filas, columns=["perturbacion", "ks_heredado", "ke_heredado",
        "ks_hoy", "ke_hoy", "ks_manana", "ke_manana"]).to_csv(
        salida / "direcciones_capital.csv", index=False)


def contraste_politicas():
    # Una misma calibración y un mismo capital heredado para cada comparación.
    k = np.linspace(1.5, 3.4, 151)
    l = np.linspace(0.36, 0.56, 81)
    a, b, d, g = 0.33, 0.97, 0.06, 0.02
    ky = a / ((1 + g) / b - 1 + d)
    cy = 1 - (g + d) * ky
    lbar = (1 - a) / (1 - a + cy)
    kbar = lbar * ky ** (1 / (1 - a))
    m = dp.Model("Un-Capital")
    m.parameters(alpha=a, beta=b, delta=d, g=g)
    m.state("k", k)
    m.discrete("l", l)
    m.local("c = k^alpha*l^(1-alpha)+(1-delta)*k-(1+g)*k(+1)")
    m.reward("log(c)+log(1-l)")
    m.subject_to("c > 0")
    sol = m.solve("vfi", tol=1e-7, distribution=False)
    A, B = modelos._matrices_un_capital(alpha=a, beta=b, delta=d, g=g, gamma=1)
    local = dsge.klein_solve(A, B, n_pre=1)
    print("SCB continua", kbar, lbar)
    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=LAMINA["completa"], layout="constrained")
    first = (k >= 1.60) & (k <= 3.26)
    one_pf = dsge.read_mod("""
        var k c l; parameters a b d g; a=.33; b=.97; d=.06; g=.02;
        model;
        c+(1+g)*k-(1-d)*k(-1)=k(-1)^a*l^(1-a);
        c/(1-l)=(1-a)*k(-1)^a*l^(-a);
        (1+g)/c=b/c(+1)*(a*k^(a-1)*l(+1)^(1-a)+1-d);
        end; initval; k=2.3594; c=.6; l=.46744; end; steady;
    """)

    def pf_points(model, starts, choices):
        ss = model.steady()
        terminal = np.array([ss[v] for v in model.variables])
        points = []
        for initial_values in starts:
            initial = terminal.copy()
            for key, level in initial_values.items():
                initial[model.variables.index(key)] = level
            path = model.solve_perfect_foresight(
                periods=100, y_init=initial, y_end=terminal
            )
            assert path.converged and path.residual_norm < 1e-8
            points.append([path.path[v].iloc[0] for v in choices])
        return np.array(points)

    def draw(ax, x, grid, local_rule, ref_grid, ref, title, center, xlabel):
        ax.plot(
            x,
            grid,
            color=".45",
            linewidth=1.35,
            drawstyle="steps-mid",
            label="VFI discreta",
        )
        ax.plot(
            x, local_rule, color=".08", linestyle="--", linewidth=1.25, label="QZ local"
        )
        ax.scatter(
            ref_grid,
            ref,
            marker="o",
            s=13,
            facecolor="white",
            edgecolor=".12",
            linewidth=0.8,
            zorder=3,
            label="Previsión perfecta",
        )
        ax.axvline(center, linewidth=0.75, linestyle=":", color=".60")
        ax.set_title(title, loc="left")
        ax.set_xlabel(xlabel)
        ax.margins(x=0.025)

    k_plot = k[first]
    ref_k = k_plot[::12]
    pf1 = pf_points(one_pf, [{"k": value} for value in ref_k], ["k", "l"])
    draw(
        axes[0, 0],
        k_plot,
        sol.policy("k(+1)").ravel()[first],
        kbar * (k_plot / kbar) ** local.G[0, 0],
        ref_k,
        pf1[:, 0],
        "A. Un capital · capital",
        kbar,
        "Capital heredado",
    )
    draw(
        axes[0, 1],
        k_plot,
        sol.policy("l").ravel()[first],
        lbar * (k_plot / kbar) ** local.F[1, 0],
        ref_k,
        pf1[:, 1],
        "B. Un capital · horas",
        kbar,
        "Capital heredado",
    )

    A2, B2, _, meta = modelos._matrices_dos_capitales(
        a_s=0.17,
        a_e=0.16,
        beta=b,
        d_s=0.03,
        d_e=0.125,
        gamma=1,
        g_a=0.006,
        g_q=0.048,
        g_n=0.008,
    )
    # Fijar horas elimina la fila de MRS y la columna l de ambos sistemas.
    qz2 = dsge.klein_solve(A2[:3, :3], B2[:3, :3], n_pre=2)
    ks, ke = np.linspace(0.65, 1.35, 35), np.linspace(0.2, 0.55, 35)
    m2 = dp.Model("Dos-Capitales")
    m2.parameters(beta=b, g_y=meta["g_y"], g_e=meta["g_e"], l=meta["l_scb"])
    m2.state("ks", ks)
    m2.state("ke", ke)
    m2.local(
        "c = ks^0.17*ke^0.16*l^0.67 + 0.97*ks + 0.875*ke - (1+g_y)*ks(+1) - (1+g_e)*ke(+1)"
    )
    m2.reward("log(c)")
    m2.subject_to("c > 0")
    sol2 = m2.solve("vfi", tol=1e-6, distribution=False)
    base = np.array([meta["ks0"], meta["ke0"]])
    # Corte de la política bidimensional: variar estructuras con equipo fijo
    # en el nodo más próximo a su estado estacionario.
    j = np.abs(ke - base[1]).argmin()
    middle = (ks >= 0.73) & (ks <= 1.24)
    ks_plot = ks[middle]
    states = np.array([ks_plot, np.full_like(ks_plot, ke[j])])
    qz_policy = base[:, None] * np.exp(qz2.G @ np.log(states / base[:, None]))
    two_pf = dsge.read_mod(f"""
        var ks ke c; parameters gy ge l; gy={meta["g_y"]}; ge={meta["g_e"]}; l={meta["l_scb"]};
        model;
        c+(1+gy)*ks-.97*ks(-1)+(1+ge)*ke-.875*ke(-1)=ks(-1)^.17*ke(-1)^.16*l^.67;
        (1+gy)/c=.97/c(+1)*(.17*ks^(-.83)*ke^.16*l^.67+.97);
        (1+ge)/c=.97/c(+1)*(.16*ks^.17*ke^(-.84)*l^.67+.875);
        end; initval; ks=.949; ke=.341; c=.379; end; steady;
    """)
    ref_ks = ks_plot[::3]
    pf2 = pf_points(
        two_pf, [{"ks": value, "ke": ke[j]} for value in ref_ks], ["ks", "ke"]
    )
    for panel, key, title in [
        (0, "ks(+1)", "C. Dos capitales · estructuras"),
        (1, "ke(+1)", "D. Dos capitales · equipo"),
    ]:
        vfi_policy = sol2.policy(key).reshape(len(ks), len(ke))[middle, j]
        draw(
            axes[1, panel],
            ks_plot,
            vfi_policy,
            qz_policy[panel],
            ref_ks,
            pf2[:, panel],
            title,
            base[0],
            "Estructuras heredadas",
        )
    for ax in axes.flat:
        ax.tick_params(labelsize=7)
    guardar(fig, "fig_a2_reglas_politica.pdf")
    print("Puntos PF por fila", len(ref_k), len(ref_ks), "equipo heredado fijo", ke[j])
    for label, local_p, global_p in [
        ("capital", kbar * (ref_k / kbar) ** local.G[0, 0], pf1[:, 0]),
        ("horas", lbar * (ref_k / kbar) ** local.F[1, 0], pf1[:, 1]),
        ("estructuras", qz_policy[0, ::3], pf2[:, 0]),
        ("equipo", qz_policy[1, ::3], pf2[:, 1]),
    ]:
        print(
            label, "max |100*(QZ/PF-1)|", np.max(np.abs(100 * (local_p / global_p - 1)))
        )


if __name__ == "__main__":
    contraste_intangible()
    direcciones_capital()
    ejemplos_egm()
    contraste_politicas()
