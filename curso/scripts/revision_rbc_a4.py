"""Experimentos de crecimiento, deuda y dinero. Ejecutar desde la raíz con
python -m scripts.revision_rbc_a4. Los CSV se guardan con la revisión del mazo.
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import fftconvolve
from scipy.stats import invwishart
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller, coint, kpss
from statsmodels.tools.sm_exceptions import InterpolationWarning
from puremacro.dsge import load_mod
from puremacro.dsge.klein import klein_solve

from figuras_curso import LAMINA, S1, S2, etiquetas_finales_con_guia, guardar, setup_style
from scripts.ciclos_rbc_a4 import DATA, ROOT, anclas_monetarias, peso_dinero
from scripts.evidencia_rbc_a4 import hp, niveles_tecnologicos

OUT = ROOT / "reviews/2026-11-28-slides04-noche"


def tecnologia():
    niveles = niveles_tecnologicos()
    poblacion = pd.read_csv(DATA / "CNP16OV.csv", index_col=0, parse_dates=True).iloc[:, 0]
    logn = np.log(poblacion.resample("QS").mean().reindex(niveles.index))
    n, d = np.exp([logn.diff().mean(), niveles.y.diff().mean()])
    print("Crecimiento trimestral n, d, nd:", n, d, n * d)
    ciclos = niveles[["a", "q"]].apply(hp)
    residuos = {}
    for nombre, serie in ciclos.items():
        rezago = serie.to_numpy()[:-1]
        actual = serie.to_numpy()[1:]
        residuos[nombre] = actual - np.polyval(np.polyfit(rezago, actual, 1), rezago)
    print(
        "Correlación a,q en niveles, ciclos HP y residuos AR de los ciclos:",
        niveles.a.corr(niveles.q),
        ciclos.a.corr(ciclos.q),
        pd.DataFrame(residuos).corr().iloc[0, 1],
    )
    filas = []
    for nombre in ["a", "q"]:
        for trans, serie, reg in [
            ("nivel", niveles[nombre], "ct"),
            ("crecimiento", niveles[nombre].diff().dropna(), "c"),
        ]:
            adf, p_adf, lag_adf, *_ = adfuller(serie, regression=reg, autolag="AIC")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", InterpolationWarning)
                kp, p_kp, lag_kp, _ = kpss(serie, regression=reg, nlags="auto")
            filas.append([nombre, trans, adf, p_adf, lag_adf, kp, p_kp, lag_kp])
    pruebas = pd.DataFrame(
        filas,
        columns=[
            "serie",
            "transformacion",
            "ADF",
            "p_ADF",
            "rezagos_ADF",
            "KPSS",
            "p_KPSS_tabla",
            "rezagos_KPSS",
        ],
    )
    pruebas.to_csv(OUT / "integracion.csv", index=False)
    print(pruebas.round(4).to_string(index=False))
    print("Engle-Granger p:", coint(niveles.a, niveles.q, trend="ct", autolag="aic")[1])
    z = niveles[["a", "q"]].diff().dropna()
    mle = VAR(z).fit(1)
    y = z.to_numpy()[1:]
    x = np.column_stack((np.ones(len(y)), z.to_numpy()[:-1]))
    b0 = np.array([[0.0, 0.0], [0.3, 0.0], [0.0, 0.3]])
    v0_inv = np.diag([1.0, 1 / 4000, 1 / 4000])
    vn = np.linalg.inv(v0_inv + x.T @ x)
    bn = vn @ (v0_inv @ b0 + x.T @ y)
    res = y - x @ bn
    sn = 2 * 0.008**2 * np.eye(2) + res.T @ res + (bn - b0).T @ v0_inv @ (bn - b0)
    rng = np.random.default_rng(4828)
    sig = invwishart.rvs(df=5 + len(y), scale=sn, size=10000, random_state=rng)
    b = bn + np.linalg.cholesky(vn) @ rng.normal(size=(len(sig), 3, 2)) @ np.linalg.cholesky(
        sig
    ).transpose(0, 2, 1)
    rho = sig[:, 0, 1] / np.sqrt(sig[:, 0, 0] * sig[:, 1, 1])

    def fila(nombre, estimacion, draws):
        return [nombre, estimacion, draws.mean(), *np.quantile(draws, [0.05, 0.95])]

    filas = [
        fila(f"{coef}_{resp}", mle.params.iloc[j, k], b[:, j, k])
        for j, coef in enumerate(["const", "L1_a", "L1_q"])
        for k, resp in enumerate(["a", "q"])
    ]
    filas.extend(
        fila(f"cov_{j}{k}", mle.sigma_u.iloc[j, k], sig[:, j, k])
        for j, k in [(0, 0), (0, 1), (1, 1)]
    )
    filas.append(fila("corr_u", mle.resid.corr().iloc[0, 1], rho))
    estimates = pd.DataFrame(filas, columns=["parametro", "MCO", "media_posterior", "P05", "P95"])
    estimates.to_csv(OUT / "var_tecnologias.csv", index=False)
    print(estimates.round(6).to_string(index=False))
    rbc_con_tendencias(bn[1:].T, bn[0])


def rbc_con_tendencias(matriz, constante):
    """RBC log consumo/ocio, con capital medido al cierre en unidades de Q_t X_t."""
    alpha, beta, delta, lbar = 0.33, 0.99, 0.025, 1 / 3
    means = np.linalg.solve(np.eye(2) - matriz, constante)
    gross_k = np.exp(means.sum() / (1 - alpha))
    h = (1 - delta) / gross_k
    ky = alpha / (1 / beta - h)
    sc = 1 - (1 - h) * ky
    phi = 1 - beta * h
    # X=(A Q^alpha)^(1/(1-alpha)); crecimiento de QX en log = (z_a+z_q)/(1-alpha).
    k, za, zq, c, l = range(5)
    A, B = np.zeros((5, 5)), np.zeros((5, 5))
    A[0, k] = ky
    B[0, [k, za, zq, c, l]] = [
        h * ky + alpha,
        -(h * ky + alpha) / (1 - alpha),
        -(h * ky + alpha) / (1 - alpha),
        -sc,
        1 - alpha,
    ]
    A[1:3, 1:3], B[1:3, 1:3] = np.eye(2), matriz
    A[3, [k, c, l]] = [phi * (1 - alpha), 1, -phi * (1 - alpha)]
    A[3, 1:3] = (phi * alpha + 1 - phi) / (1 - alpha)
    B[3, c] = 1
    B[4, [k, za, zq, c, l]] = [
        -alpha,
        alpha / (1 - alpha),
        alpha / (1 - alpha),
        1,
        alpha + lbar / (1 - lbar),
    ]
    sol = klein_solve(A, B, n_pre=3, strict=False)
    assert sol.eu == (1, 1) and np.max(abs(np.linalg.eigvals(sol.G))) < 1
    rules = np.vstack((np.eye(3), sol.F))
    np.testing.assert_allclose(A @ rules @ sol.G, B @ rules, atol=1e-9)

    def residuos_en_niveles(estado):
        # Comprobación independiente a partir de factibilidad, trabajo y Euler originales.
        siguiente = sol.G @ estado
        cons, horas = sol.F @ estado
        cons1, horas1 = sol.F @ siguiente
        crec = sum(estado[1:]) / (1 - alpha)
        crec1 = sum(siguiente[1:]) / (1 - alpha)
        y = alpha * (estado[0] - crec) + (1 - alpha) * horas
        y1 = alpha * (siguiente[0] - crec1) + (1 - alpha) * horas1
        recursos = (
            np.exp(y)
            + h * ky * np.exp(estado[0] - crec)
            - sc * np.exp(cons)
            - ky * np.exp(siguiente[0])
        )
        trabajo = (1 - lbar) / (1 - lbar * np.exp(horas)) - np.exp(y - horas - cons)
        euler = np.exp(-cons) - beta * np.exp(-cons1) * (
            alpha / ky * np.exp(y1 - siguiente[0]) + h * np.exp(-crec1)
        )
        return np.array([recursos, trabajo, euler])

    for direccion in np.eye(3):
        paso = 1e-5 * direccion
        derivada = (residuos_en_niveles(paso) - residuos_en_niveles(-paso)) / (2e-5)
        np.testing.assert_allclose(derivada, 0, atol=2e-8)
    rows = []
    for j, name in enumerate(["PTF", "equipo"]):
        state = np.zeros(3)
        state[j + 1] = 0.01
        x = 0.0
        for t in range(121):
            cons, labor = sol.F @ state
            a, q = state[1:]
            x += (a + alpha * q) / (1 - alpha)
            y = alpha * (state[k] - (a + q) / (1 - alpha)) + (1 - alpha) * labor
            invest = (y - sc * cons) / (1 - sc)
            rows.append(
                [name, t, 100 * (x + y), 100 * (x + cons), 100 * (x + invest), 100 * labor, 100 * x]
            )
            state = sol.G @ state
    df = pd.DataFrame(
        rows,
        columns=[
            "innovacion",
            "h",
            "PIB_pct_log",
            "consumo_pct_log",
            "inversion_pct_log",
            "horas_pct_log",
            "tendencia_pct_log",
        ],
    )
    df.to_csv(OUT / "rbc_tecnologias_permanentes.csv", index=False)
    print(df[df.h.isin([0, 8, 120])].round(3).to_string(index=False))


def deuda():
    """Bono real de un trimestre. El costo de la deuda heredada está predeterminado."""
    alpha, beta, delta, nu, lbar = 0.33, anclas_monetarias()["beta"], 0.025, 1.5, 1 / 3
    tau, gshare, phi, persistence, sigma = 0.25, 0.15, 0.08, 0.80, 2.0
    gross = 1 / beta
    ky = alpha * (1 - tau) / (gross - 1 + delta)
    cy = 1 - gshare - delta * ky
    gamma = 1 - beta * (1 - delta)
    k, debt, rate, tax, gov, c, l = range(7)
    filas = []
    for dbar in [0.60, 1.0]:
        A, B = np.zeros((7, 7)), np.zeros((7, 7))
        A[0, k] = ky
        B[0, [k, gov, c, l]] = [(1 - delta) * ky + alpha, -1, -cy, 1 - alpha]
        A[1, debt] = 1
        B[1, [debt, rate, gov, tax, k, l]] = [
            gross - phi / 4,
            gross * dbar,
            1 / 4,
            -1 / 4,
            -tau * alpha / 4,
            -tau * (1 - alpha) / 4,
        ]
        A[2, [rate, c]] = [1, -sigma]
        B[2, c] = -sigma
        A[3, tax], B[3, tax] = 1, persistence
        A[4, gov], B[4, gov] = 1, persistence
        A[5, [k, l, c, tax, debt]] = [
            gamma * (1 - alpha),
            -gamma * (1 - alpha),
            sigma,
            gamma / (1 - tau),
            gamma * phi / (1 - tau),
        ]
        B[5, c] = sigma
        B[6, [k, l, c, tax, debt]] = [
            -alpha,
            alpha + nu * lbar / (1 - lbar),
            sigma,
            1 / (1 - tau),
            phi / (1 - tau),
        ]
        sol = klein_solve(A, B, n_pre=5, strict=False)
        assert sol.eu == (1, 1) and np.max(abs(np.linalg.eigvals(sol.G))) < 1
        rules = np.vstack((np.eye(5), sol.F))
        np.testing.assert_allclose(A @ rules @ sol.G, B @ rules, atol=1e-9)
        for ix, choque, shock in [(tax, "impuesto", 0.01), (gov, "gasto", -0.01)]:
            s = np.zeros(5)
            s[ix] = shock
            for h in range(41):
                cons, labor = sol.F @ s
                y = alpha * s[k] + (1 - alpha) * labor
                tax_rate = s[tax] + phi * s[debt]
                ns = sol.G @ s
                presupuesto = gross * (s[debt] + dbar * s[rate]) + (s[gov] - tax_rate - tau * y) / 4
                np.testing.assert_allclose(ns[debt], presupuesto, atol=1e-10)
                filas.append(
                    [
                        dbar,
                        choque,
                        h,
                        100 * y,
                        100 * cons,
                        100 * labor,
                        100 * ns[debt],
                        100 * tax_rate,
                        100 * gross * ns[rate],
                    ]
                )
                s = ns
    df = pd.DataFrame(
        filas,
        columns=[
            "deuda_base",
            "medida",
            "h",
            "PIB_pct",
            "consumo_pct",
            "horas_pct",
            "deuda_fin_pp_PIB_anual",
            "impuesto_pp",
            "interes_nuevo_pp",
        ],
    )
    df.to_csv(OUT / "consolidacion.csv", index=False)
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=LAMINA["ancha_baja"], sharey=True)
    fig.subplots_adjust(left=0.12, right=0.86, top=0.84, bottom=0.24, wspace=0.43)
    for ax, medida, titulo in zip(
        axes, ["impuesto", "gasto"], ["Subida del impuesto", "Recorte del gasto"]
    ):
        for valor, estilo in [(0.6, S1), (1.0, S2)]:
            path = df[(df.deuda_base == valor) & (df.medida == medida)]
            ax.plot(
                np.r_[0, path.h + 1],
                np.r_[0.0, path.deuda_fin_pp_PIB_anual],
                label=f"{valor:.0%}",
                **estilo,
            )
        ax.set_title(titulo, fontsize=8.5)
        ax.set_xlim(0, 41)
        ax.set_xticks([0, 8, 20, 40])
        ax.set_xlabel("Trimestres")
        ax.axhline(0, color=".6", linewidth=0.5)
    axes[0].set_ylabel("Deuda (puntos de PIB anual)")
    etiquetas_finales_con_guia(axes[1], fontsize=7)
    guardar(fig, "fig_a4_consolidacion_deuda.pdf")
    print(df[df.h.isin([0, 7])].round(3).to_string(index=False))


def momentos_monetarios():
    """Trayectorias lineales emparejadas y comprobación con la covarianza de las IRF."""
    shocks = ["e_a", "e_q", "e_tau", "e_g", "e_zeta", "e_theta", "e_m"]
    escalas = 0.20 * np.array([0.007332, 0.007933, 0.006, 0.025, 0.01, 0.01, 0.005])
    innovations = np.random.default_rng(1948).normal(size=(40500, len(shocks)))
    names = ["y", "c", "l", "pi", "i_nom"]
    rows = []
    for etiqueta, archivo, extra in [
        ("MIU separable", "miu", {}),
        ("CIA consumo", "cia", {}),
        ("CIA consumo e inversión", "cia", {"cash_i": 1}),
    ]:
        pars = dict(
            taubar=0.25, gshare=0.15, rho_a=0.6573, rho_q=0.8685, **anclas_monetarias(), **extra
        )
        if archivo == "miu":
            pars["omega_c"] = peso_dinero(-1, pars)
        modelo = load_mod(ROOT / "modelos" / f"a4_rbc_{archivo}.mod", params=pars)
        ss = modelo.steady_state
        units = np.array([100 / ss[v] if v in ["y", "c", "l"] else 100 for v in names])
        responses = np.stack(
            [
                modelo.irf(sh, horizon=500, size=sd)[names].to_numpy() * units
                for sh, sd in zip(shocks, escalas)
            ]
        )
        paths = np.zeros((len(innovations), len(names)))
        for j, kernel in enumerate(responses):
            for v in range(len(names)):
                paths[:, v] += fftconvolve(innovations[:, j], kernel[:, v], mode="full")[
                    : len(paths)
                ]
        paths = paths[500:]
        covariance = np.cov(paths.T)
        exact = np.einsum("jhv,jhw->vw", responses, responses)
        np.testing.assert_allclose(np.diag(covariance), np.diag(exact), rtol=0.05)
        sd_y, sd_c, sd_l, sd_pi, _ = np.sqrt(np.diag(covariance))
        rmin = 100 * ss["i_nom"] + paths[:, -1].min()
        if archivo == "cia":
            assert rmin > 0
        rows.append(
            [
                etiqueta,
                sd_y,
                sd_c / sd_y,
                sd_l / sd_y,
                covariance[0, 1] / (sd_y * sd_c),
                sd_pi,
                rmin,
                np.sqrt(exact[0, 0]),
            ]
        )
    df = pd.DataFrame(
        rows,
        columns=[
            "modelo",
            "sd_PIB_pct",
            "sdC_sdY",
            "sdL_sdY",
            "corr_CY",
            "sd_inflacion_pp",
            "min_tasa_pp",
            "sd_PIB_teorica_pct",
        ],
    )
    df.to_csv(OUT / "momentos_monetarios.csv", index=False)
    print(df.round(5).to_string(index=False))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    tecnologia()
    deuda()
    momentos_monetarios()
