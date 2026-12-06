"""Experimentos del Mazo 4. Desde la raíz: python -m scripts.experimentos_rbc_a4."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from puremacro.dsge import load_mod, solve_transition
from scripts.ciclos_rbc_a4 import _solve_rbc_klein, anclas_monetarias, peso_dinero, DATA, ROOT
from figuras_curso import guardar, setup_style, etiquetar, LAMINA, S1, S2, S3

# AR(1) de los ciclos HP de Fernald y del precio relativo, 1948T1–2019T4.
TEC = dict(rho_a=0.6573, rho_q=0.8685, nu=1.0)
FISCO = dict(tau_ss=0.25, gy_ss=0.15)
SD = np.array([0.007332, 0.007933, 0.006, 0.025])


def respuestas(sol, ss, h=40):
    """Columnas a, q logarítmicos, tasa en niveles y gasto logarítmico; impulsos unitarios."""
    s = np.eye(5)[:, 1:]
    rutas = []
    for _ in range(h):
        c, l = sol.F @ s
        y = s[1] + ss["alpha"] * s[0] + (1 - ss["alpha"]) * l
        sn = sol.G @ s
        inv = (sn[0] - (1 - ss["delta"]) * s[0]) / ss["delta"] - s[2]
        gy = 1 - ss["cy"] - ss["iy"]
        np.testing.assert_allclose(y, ss["cy"] * c + ss["iy"] * inv + gy * s[4], atol=1e-10)
        rutas.append([y, c, l, inv])
        s = sn
    return np.asarray(rutas)


def tecnologias_fisco():
    for fiscal in [False, True]:
        pars = {**TEC, **(FISCO if fiscal else {})}
        sol, ss = _solve_rbc_klein(**pars)
        irf = respuestas(sol, ss)
        n = 4 if fiscal else 2
        # Para una innovación de 1% log o una subida del impuesto de 1 pp,
        # las elasticidades dan las respuestas en porcentajes (100 x .01).
        fig, axes = plt.subplots(1, n, figsize=LAMINA["ancha_baja"], layout="constrained")
        for j, ax in enumerate(axes):
            for m, (nombre, sty) in enumerate(zip(["PIB", "Consumo", "Horas"], [S1, S2, S3])):
                ax.plot(irf[:, m, j], label=nombre, **sty)
            ax.axhline(0, color="0.6", lw=0.6)
            ax.set_title(["PTF", "Eficiencia", "Impuesto", "Gasto"][j])
            ax.set_xticks([0, 20, 40])
        axes[(n - 1) // 2].set_xlabel("Trimestres")
        axes[0].set_ylabel("Desviación (%)")
        if not fiscal:
            etiquetar(axes[1], donde=4, fontsize=7, fuera=False)
        tag = "fiscales" if fiscal else "tecnologias"
        guardar(fig, f"fig_a4_impulsos_{tag}.pdf")
        num = np.cumsum((irf[:, :, :n] * SD[:n]) ** 2, axis=0)
        vd = num / num.sum(axis=2, keepdims=True)
        hs = np.array([1, 4, 8, 20, 40])
        fig, axes = plt.subplots(1, 3, figsize=LAMINA["ancha"], sharey=True, layout="constrained")
        for m, ax in enumerate(axes):
            base = np.zeros(len(hs))
            for j, (nombre, col, hatch) in enumerate(
                zip(
                    ["PTF", "Inversión", "Impuesto", "Gasto"],
                    [".16", ".55", ".77", ".95"],
                    ["", "//", "..", "xx"],
                )
            ):
                if j >= n:
                    break
                altura = 100 * vd[hs - 1, m, j]
                ax.bar(
                    np.arange(len(hs)),
                    altura,
                    bottom=base,
                    color=col,
                    edgecolor="white",
                    lw=0.5,
                    hatch=hatch,
                    label=nombre,
                )
                if m == 2:
                    ax.annotate(
                        nombre,
                        (4.42, base[-1] + altura[-1] / 2),
                        (2, 0),
                        textcoords="offset points",
                        va="center",
                        fontsize=6.5,
                        annotation_clip=False,
                    )
                base += altura
            ax.set_xticks(np.arange(len(hs)), hs)
            ax.set_title(["PIB", "Consumo", "Horas"][m])
            ax.set_ylim(0, 100)
        axes[0].set_ylabel("Varianza del error (%)")
        axes[1].set_xlabel("Trimestres")
        guardar(fig, f"fig_a4_fevd_{tag}.pdf")
        print(
            tag,
            "IRF h=0 (filas y,c,l,i)",
            irf[0, :, :n].round(3),
            "FEVD h=40",
            vd[-1, :, :n].round(3),
        )
    filas = []
    for nombre, elast in [("Complementos", 0.5), ("Complementos", 0.8), ("Cobb–Douglas", 1.0), ("Sustitutos", 2.0)]:
        gamma = 0.15 * (1 / elast - 1.0)
        sol, ss = _solve_rbc_klein(**TEC, **FISCO, elasticidad_cruzada_uc=gamma)
        irf = respuestas(sol, ss)[0, :, 3]
        filas.append([nombre, elast, gamma, *(irf[[0, 1, 2, 3]]), irf[0] / FISCO["gy_ss"]])
    print(
        pd.DataFrame(filas, columns=["caso", "eta", "gamma", "y", "c", "l", "i", "dy_dg"]).round(4)
    )


def bloques_monetarios():
    filas = []
    for nombre in ["miu", "cia"]:
        params = dict(
            taubar=0.25,
            gshare=0.15,
            psi=0.0,
            rho_q=TEC["rho_q"],
            rho_a=TEC["rho_a"],
            **anclas_monetarias(),
        )
        if nombre == "miu":
            params["omega_c"] = peso_dinero(-1, params)
        m = load_mod(ROOT / "modelos" / f"a4_rbc_{nombre}.mod", params=params)
        ss = m.steady_state
        for shock in ["e_a", "e_q", "e_tau", "e_g", "e_zeta", "e_theta", "e_m"]:
            irf = m.irf(shock, horizon=12, size=0.01).iloc[0]
            filas.append(
                (
                    nombre,
                    shock,
                    *(100 * irf[v] / ss[v] for v in ["y", "c", "l", "i"]),
                    100 * irf["i_nom"],
                )
            )
    d = pd.DataFrame(filas, columns=["modelo", "choque", "y", "c", "l", "i", "tasa_pp"])
    d.to_csv(DATA / "a4_miu_cia_choques.csv", index=False)
    print(d.round(3).to_string(index=False))
    m = load_mod(ROOT / "modelos/a4_capital_intangible.mod")
    ss = m.steady_state
    np.testing.assert_allclose(ss["isoft"] / (ss["isoft"] + ss["it"]), 0.41)
    for shock in ["e_t", "e_s"]:
        df = m.irf(shock, horizon=8, size=0.01)
        print(
            "intangibles",
            shock,
            (100 * df[["y", "c", "l", "it", "isoft"]] / ss[["y", "c", "l", "it", "isoft"]])
            .iloc[[0, 4]]
            .round(3),
        )


def piso_inversion():
    alpha, beta, delta, nu, lbar, rho = 0.33, 0.99, 0.025, 1.5, 0.33, 0.95
    rk = 1 / beta - 1 + delta
    yk = rk / alpha
    sol, ss = _solve_rbc_klein(nu=nu, l_ss=lbar, rho_a=rho)

    def reconstruir(kprev, a):
        s = np.array([kprev, a, 0.0, 0.0, 0.0])
        c, l = sol.F @ s
        y = a + alpha * kprev + (1 - alpha) * l
        k = (sol.G @ s)[0]
        j = k - (1 - delta) * kprev
        return np.array([a, k, c, l, y, j, 0.0])

    def ecuaciones(lead, actual, lag, shock):
        a, k, c, l, y, j, xi = actual
        # Utilidades marginales relativas a la del estado estacionario, sigma=1.
        muc = 1 / (1 + c)
        muc_siguiente = 1 / (1 + lead[2])
        retorno = rk * (1 + lead[4]) / (1 + k) + 1 - delta
        return np.array(
            [
                a - rho * lag[0] - shock[0],
                1 + y - np.exp(a) * (1 + lag[1]) ** alpha * (1 + l) ** (1 - alpha),
                (1 + c) * ((1 - lbar * (1 + l)) / (1 - lbar)) ** (-nu) - (1 + y) / (1 + l),
                yk * y - (yk - delta) * c - j,
                k - (1 - delta) * lag[1] - j,
                muc - xi - beta * (muc_siguiente * retorno - (1 - delta) * lead[6]),
                j + delta,
            ]
        )

    h = 160
    impulso = np.log(0.90)
    shock = np.zeros((h, 1))
    shock[0] = impulso
    lineal = np.zeros((h, 7))
    lineal[0] = reconstruir(0.0, impulso)
    for t in range(1, h):
        lineal[t] = reconstruir(lineal[t - 1, 1], rho * lineal[t - 1, 0])

    def terminal(x):
        return reconstruir(x[1], rho * x[0])

    res = solve_transition(
        ecuaciones,
        y_init=np.zeros(7),
        y_end=np.zeros(7),
        shocks=shock,
        variable_names=["a", "k", "c", "l", "y", "j", "xi"],
        initial_path=lineal,
        terminal_policy=terminal,
        mcp=True,
        mcp_bounds={"xi": (0.0, None)},
        mcp_equations={"xi": (6, 1)},
        tol=1e-10,
        max_iter=80,
    )
    if not res.converged:
        raise RuntimeError(res.summary())
    nl = res.path.to_numpy()
    assert min(lineal[:, 5] + delta) > 0 and min(nl[:, 5] + delta) > 0
    for t, x in enumerate(nl):
        lead = nl[t + 1] if t + 1 < h else terminal(x)
        lag = nl[t - 1] if t else np.zeros(7)
        e = ecuaciones(lead, x, lag, shock[t])
        assert np.max(abs(e[:-1])) < 1e-8 and abs(x[-1] * e[-1]) < 1e-8
    print(
        "PTF -10%, impacto (i/ybar, c, y) en %",
        [(100 * (x[0, 5] + delta) / yk, 100 * x[0, 2], 100 * x[0, 4]) for x in [lineal, nl]],
    )
    fig, axes = plt.subplots(1, 2, figsize=LAMINA["ancha_baja"], layout="constrained")
    for x, lab, sty in [(lineal, "Lineal y OccBin", S1), (nl, "No lineal", S2)]:
        axes[0].plot(100 * (delta + x[:31, 5]) / yk, label=lab, **sty)
        axes[1].plot(100 * x[:31, 2], label=lab, **sty)
    axes[0].axhline(0, lw=0.7, color="0.5")
    axes[0].set_title("Inversión bruta")
    axes[0].set_ylabel("% del PIB estacionario")
    axes[1].set_title("Consumo")
    axes[1].set_ylabel("Desviación (%)")
    etiquetar(axes[1], donde=12, fontsize=7, fuera=False)
    for ax in axes:
        ax.set_xlabel("Trimestres")
    guardar(fig, "fig_a4_piso_diez.pdf")


if __name__ == "__main__":
    setup_style()
    tecnologias_fisco()
    bloques_monetarios()
    piso_inversion()
