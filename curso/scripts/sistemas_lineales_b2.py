"""Reproduce las matrices y contrasta las respuestas del Mazo 8.

Ejecutar desde MAV con el entorno del curso: python -m scripts.sistemas_lineales_b2
"""

import json
from pathlib import Path

import numpy as np
from puremacro.dsge import load_mod
from puremacro.dsge.klein import klein_solve
from puremacro.dsge.occbin import OccBinConstraint, solve_occbin
from puremacro.models.hank_sequence_space import (
    _solve_two_asset_household_block,
    _two_asset_jacobians,
    solve_hank_sequence_space,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "notebooks/data_curso"
MODELOS = ROOT / "modelos"


def comprobar(actual, referencia, atol=2e-9):
    np.testing.assert_allclose(actual, referencia, atol=atol, rtol=0.0, equal_nan=False)
    return float(np.max(np.abs(np.asarray(actual) - referencia)))


def sistema(estados, controles, exogenas, filas, A, B, D, N):
    """Klein ordena (x heredado, z observado, y). Uhlig iguala coeficientes."""
    A, B, D, N = (np.asarray(x, dtype=float) for x in (A, B, D, N))
    n, nz, m = len(estados), len(exogenas), len(controles)
    proceso = np.eye(nz, n + nz + m, k=n)
    AK = np.vstack((np.column_stack((A[:, :n], 0 * D, A[:, n:])), proceso))
    BK = np.vstack((np.column_stack((B[:, :n], D, B[:, n:])), N @ proceso))
    klein = klein_solve(AK, BK, n_pre=n + nz, strict=True)

    # Iteración hacia atrás sobre la regla del periodo siguiente, iniciada en cero.
    R = np.zeros((m, n))
    P = np.empty((n, n))
    if n:
        for _ in range(5000):
            T = np.vstack((np.eye(n), R))
            regla = np.linalg.solve(np.column_stack((A @ T, -B[:, n:])), B[:, :n])
            cambio = np.max(np.abs(regla[n:] - R))
            P, R = regla[:n], regla[n:]
            if cambio < 1e-13:
                break
        else:
            raise ArithmeticError("La iteración de los coeficientes endógenos no convergió")
        if np.max(np.abs(np.linalg.eigvals(P))) >= 1:
            raise ArithmeticError("La regla endógena no es estable")

    # Todos los impulsos de estas calibraciones son AR(1) independientes o ruido blanco.
    comprobar(N, np.diag(np.diag(N)))
    T = np.vstack((np.eye(n), R))
    impactos = np.column_stack(
        [
            np.linalg.solve(np.column_stack((A @ T, rho * A[:, n:] - B[:, n:])), D[:, j])
            for j, rho in enumerate(N.diagonal())
        ]
    )
    Q, S = impactos[:n], impactos[n:]
    U = np.vstack((np.zeros((n, nz)), S))
    comprobar(A @ (T @ Q + U @ N), B @ U + D)
    if n:
        comprobar(A @ T @ P, B @ T)
    error = comprobar(np.block([[P, Q], [R, S]]), np.vstack((klein.G[:n], klein.F)))
    return dict(
        estados=estados,
        controles=controles,
        exogenas=exogenas,
        filas=filas,
        A=A,
        B=B,
        D=D,
        N=N,
        P=P,
        Q=Q,
        R=R,
        S=S,
        error_klein_uc=error,
    )


def trayectoria(mod, impulso, horizonte):
    """En cada fila guarda el acervo de inicio, el acervo de cierre y los controles."""
    x = np.zeros(len(mod["estados"]))
    z = np.asarray(impulso, dtype=float)
    inicio, cierre, controles = [], [], []
    for _ in range(horizonte):
        inicio.append(x)
        controles.append(mod["R"] @ x + mod["S"] @ z)
        x = mod["P"] @ x + mod["Q"] @ z
        cierre.append(x)
        z = mod["N"] @ z
    return np.array(inicio), np.array(cierre), np.array(controles)


def rbc(margen, nu, horas, rho, choque_margen):
    alpha, beta, delta = 0.33, 0.99, 0.025
    b = 1 - alpha
    rk = 1 / beta - 1 + delta
    sk = alpha / (margen * rk)
    sc, f, chi = 1 - delta * sk, beta * rk, alpha + nu * horas / (1 - horas)
    D = [[0], [-f * rho], [-1]] if choque_margen else [[1], [f * rho], [1]]
    return sistema(
        ["k"],
        ["c", "l"],
        ["margen" if choque_margen else "PTF"],
        ["recursos", "Euler", "trabajo"],
        [[sk, 0, 0], [f * b, 1, -f * b], [0, 0, 0]],
        [[(1 - delta) * sk + alpha, -sc, b], [0, 1, 0], [alpha, -1, -chi]],
        D,
        [[rho]],
    )


def modelos_reales(datos_ma):
    margen = rbc(1.2, 1.0, 1 / 3, 0.9, True)
    margen["impulso_figura"] = [0.01]
    k, kp, controles = trayectoria(margen, margen["impulso_figura"], 21)
    l = controles[:, 1]
    margen["irf_1pct"] = dict(
        producto=100 * (0.33 * k[:, 0] + 0.67 * l),
        horas=100 * l,
        inversion=100 * (kp[:, 0] - 0.975 * k[:, 0]) / 0.025,
        margen=0.9 ** np.arange(21),
    )
    # La figura original resuelve por separado sus cuatro ecuaciones en otro orden.
    from unittest.mock import patch
    import matplotlib.pyplot as plt
    import figuras_curso as figuras

    with patch.object(figuras, "guardar") as guardar:
        figuras.fig_monopolistic_irf()
    figura = guardar.call_args.args[0]
    for eje, serie in zip(figura.axes, margen["irf_1pct"].values(), strict=True):
        comprobar(serie, eje.lines[1].get_ydata())
    plt.close(figura)

    # PureMacro prueba la firma de las ecuaciones en un vector de ceros antes de calcular el EE.
    with np.errstate(divide="ignore"):
        base = load_mod(MODELOS / "rbc_canonico.mod")
    competitivo = rbc(1.0, 1.5, base.steady_state["l"], 0.95, False)
    horizonte = len(datos_ma["RBC"]["y"])
    competitivo["impulso_figura"] = [0.007]
    k, _, controles = trayectoria(competitivo, competitivo["impulso_figura"], horizonte)
    l = controles[:, 1]
    prod = 0.007 * 0.95 ** np.arange(horizonte) + 0.33 * k[:, 0] + 0.67 * l
    for clave, valor in (("y", prod), ("l", l), ("prod", prod - l)):
        comprobar(100 * valor, datos_ma["RBC"][clave], 3e-7)
    return margen, competitivo


def precios_y_nk(datos_nk):
    beta, sigma, fx, fp, ri = 0.99, 1.0, 0.125, 1.5, 0.75
    theta, rc = 0.75, 0.8
    pendiente = (1 - theta) * (1 - beta * theta) / theta
    # Pendiente de Phillips de la lámina de la NKPC, igual que en new_keynesian_3eq.mod:
    # varphi = nu*lbar/(1-lbar) = .5 (inversa de Frisch) y alpha = .33.
    varphi, alpha = 0.5, 0.33
    kappa = pendiente * (sigma + (varphi + alpha) / (1 - alpha))
    precios = sistema(
        [], ["inflacion"], ["costo_marginal"], ["Phillips"], [[beta]], [[1]], [[-pendiente]], [[rc]]
    )
    comprobar(precios["S"], [[pendiente / (1 - beta * rc)]])
    exog = ["tasa_natural", "costos", "innovacion_monetaria"]
    N = np.diag([0.5, 0.5, 0.0])
    simple = sistema(
        [],
        ["brecha", "inflacion"],
        exog,
        ["IS con Taylor", "Phillips"],
        [[sigma, 1], [0, beta]],
        [[sigma + fx, fp], [-kappa, 1]],
        [[-1, 0, 1], [0, -1, 0]],
        N,
    )
    nk = sistema(
        ["tasa_nominal"],
        ["brecha", "inflacion"],
        exog,
        ["IS", "Phillips", "Taylor"],
        [[1, -sigma, -1], [0, 0, beta], [1, 0, 0]],
        [[0, -sigma, 0], [0, -kappa, 1], [ri, (1 - ri) * fx, (1 - ri) * fp]],
        [[1, 0, 0], [0, -1, 0], [0, 0, 1]],
        N,
    )
    nk["Sigma"] = np.diag([0.005, 0.005, 0.0025])
    for j, nombre in enumerate(("demanda", "oferta", "monetario")):
        size = nk["Sigma"][j, j]
        _, i, obs = trayectoria(nk, np.eye(3)[j] * size, len(datos_nk[nombre]["y_gap"]))
        for var, serie in (
            ("y_gap", 100 * obs[:, 0]),
            ("pi_anual", 400 * obs[:, 1]),
            ("i_anual", 400 * i[:, 0]),
        ):
            comprobar(serie, datos_nk[nombre][var])
    return precios, simple, nk


def dmp():
    beta, s, gamma, phi, p, rho = 0.99 ** (1 / 3), 0.034, 0.72, 0.5, 0.45, 0.9
    h = beta * (1 - s)
    # A = theta = 1 en el estacionario, p = q y b = .4.
    kap = (1 - gamma) * 0.6 / ((1 - h) / p + gamma)
    ca, du, bu = (1 - gamma) * p / kap, (1 - s) / (1 + p), p * (1 - phi) / (1 + p)
    mod = sistema(
        ["desempleo"],
        ["tension"],
        ["PTF"],
        ["flujo laboral al cierre", "libre entrada"],
        [[1, 0], [0, h * phi]],
        [[du, -bu], [0, phi + gamma * p]],
        [[0], [-ca]],
        [[rho]],
    )
    st = ca / (phi * (1 - h * rho) + gamma * p)
    comprobar(mod["S"], [[st]])
    comprobar(mod["Q"], [[-bu * st]])
    comprobar(mod["P"], [[du]])
    comprobar(mod["R"], [[0]])
    mod["parametros"] = dict(beta=beta, s=s, gamma=gamma, phi=phi, p=p, rho=rho, kappa=kap)
    return mod


def merz(datos_ma):
    with np.errstate(divide="ignore"):
        modelo = load_mod(MODELOS / "merz_andolfatto.mod")
    nombres = list(modelo.variables)
    ss = np.array([modelo.steady_state[v] for v in nombres])
    lag, hoy, lead = [np.asarray(a) * ss for a in (modelo.A_minus, modelo.A_0, modelo.A_plus)]
    estados, controles = ["k", "n"], ["lam", "mum"]
    auxiliares = ["c", "x", "l", "v", "y", "m", "B"]
    ix, iy, iw = ([nombres.index(v) for v in vs] for vs in (estados, controles, auxiliares))
    iz = nombres.index("a")
    estaticas, dinamicas = [0, 1, 4, 5, 6, 7, 8], [2, 3, 9, 10]
    pred_control = np.column_stack((lag[:, ix], hoy[:, iy]))
    # Los siete controles intraperiodo se reconstruyen como w_t = H (v_t, z_t).
    H = -np.linalg.solve(
        hoy[np.ix_(estaticas, iw)], np.column_stack((pred_control, hoy[:, iz]))[estaticas]
    )
    rho = 0.95
    adel_aux = lead[np.ix_(dinamicas, iw)]
    hoy_aux = hoy[np.ix_(dinamicas, iw)]
    A = np.column_stack((hoy[:, ix], lead[:, iy]))[dinamicas] + adel_aux @ H[:, :-1]
    B = -pred_control[dinamicas] - hoy_aux @ H[:, :-1]
    D = -(hoy[:, iz] + rho * lead[:, iz])[dinamicas] - (hoy_aux + rho * adel_aux) @ H[:, -1]
    escala = np.max(np.abs(np.column_stack((A, B, D))), axis=1)[:, None]
    mod = sistema(
        estados,
        controles,
        ["PTF"],
        ["recursos", "empleo", "Euler capital", "valor empleo"],
        A / escala,
        B / escala,
        D[:, None] / escala,
        [[rho]],
    )
    horizonte = len(datos_ma["MA"]["y"])
    k_n, cierre, sombras = trayectoria(mod, [0.007], horizonte)
    z = 0.007 * rho ** np.arange(horizonte)
    aux = np.column_stack((k_n, sombras, z)) @ H.T
    w = dict(zip(auxiliares, aux.T))
    n_ss = modelo.steady_state["n"]
    ref = modelo.irf("e_a", horizonte - 1, size=0.007)
    for vs, bloque in ((auxiliares, aux), (estados, cierre), (controles, sombras)):
        for j, v in enumerate(vs):
            comprobar(bloque[:, j], ref[v].to_numpy() / modelo.steady_state[v], 1e-8)
    # theta = v/[x(1-n_inicial)] y prod = y/(n_inicial*l).
    observables = dict(
        y=w["y"],
        n=cierre[:, 1],
        v=w["v"],
        theta=w["v"] - w["x"] + n_ss / (1 - n_ss) * k_n[:, 1],
        prod=w["y"] - k_n[:, 1] - w["l"],
    )
    for clave, serie in observables.items():
        comprobar(100 * serie, datos_ma["MA"][clave], 3e-7)
    mod.update(
        Sigma=[[0.007]],
        auxiliares=auxiliares,
        H=H,
        columnas_H=estados + controles + ["PTF"],
        irf_07pct={k: 100 * v for k, v in observables.items()},
    )
    return mod


def piso():
    sigma, beta, kappa, fx, fp = 1.0, 0.99, 0.1, 0.125, 1.5
    N = np.diag([0.8, 0.0])
    A = np.array([[sigma, 1, 0], [0, beta, 0], [0, 0, 0.0]])
    B = np.array([[sigma, 0, 1], [-kappa, 1, 0], [fx, fp, -1.0]])
    D = np.array([[-sigma, 0], [0, 0], [0, 1.0]])
    normal = sistema(
        [],
        ["brecha", "inflacion", "tasa_nominal"],
        ["demanda", "innovacion_monetaria"],
        ["IS", "Phillips", "politica"],
        A,
        B,
        D,
        N,
    )
    Bp, Dp = B.copy(), D.copy()
    Bp[2], Dp[2] = [0, 0, -1], [0, 0]
    piso_tasa = -0.01
    dp = np.array([0.0, 0.0, piso_tasa])
    ref = load_mod(MODELOS / "nk_zlb_ref.mod")
    cons = load_mod(MODELOS / "nk_zlb_cons.mod", strict=False)
    restriccion = OccBinConstraint(variable="r", operator="<", threshold=piso_tasa)
    tramos = {}
    for g0 in (-0.025, 0.025):
        horizonte = 30
        g = g0 * N[0, 0] ** np.arange(horizonte)
        activos = np.zeros(horizonte, dtype=bool)
        for _ in range(50):
            a = np.zeros(3)
            S = normal["S"]
            senda = np.empty((horizonte, 3))
            for t in reversed(range(horizonte)):
                Bj, Dj, dj = (Bp, Dp, dp) if activos[t] else (B, D, np.zeros(3))
                a = np.linalg.solve(Bj, A @ a - dj)
                S = np.linalg.solve(Bj, A @ S @ N - Dj)
                senda[t] = a + S[:, 0] * g[t]
            sombra = fx * senda[:, 0] + fp * senda[:, 1]
            nuevos = sombra < piso_tasa
            if np.array_equal(activos, nuevos):
                break
            activos = nuevos
        else:
            raise ArithmeticError("La secuencia de regímenes no convergió")
        comprobar(senda[:, 2], np.maximum(piso_tasa, sombra))
        ref_path = solve_occbin(ref, cons, restriccion, np.array([0.0, g0]), horizon=horizonte)
        if not ref_path.converged:
            raise ArithmeticError("OccBin no convergió")
        comprobar(activos.astype(int), ref_path.regimes)
        error = comprobar(senda, ref_path.simulated_path[["y", "pi", "r"]].to_numpy())
        tramos[str(g0)] = dict(regimen_piso=activos.astype(int), y_pi_i=senda, error_occbin=error)
    return dict(
        normal=normal, B_piso=Bp, D_piso=Dp, d_piso=dp, d_normal=np.zeros(3), trayectorias=tramos
    )


def secuencias(datos):
    """Cierre matricial en fechas, reconstruido a partir de los jacobianos del hogar."""
    params = datos["parametros_hank"]
    T = params["T"]
    I, L = np.eye(T), np.eye(T, k=1)
    innovacion = params["shock_magnitude"] * params["shock_rho"] ** np.arange(T)
    h1 = solve_hank_sequence_space(**params)
    h2 = _solve_two_asset_household_block()
    if not h1.ss_converged or not h2.converged:
        raise ArithmeticError("La distribución estacionaria no convergió")
    J = _two_asset_jacobians(h2, T)
    c2y, c2r = J["J_C_Y"], J["J_C_rb"] + 0.5 * J["J_C_ra"]
    chiy, chir = J["J_CHI_Y"], J["J_CHI_rb"] + 0.5 * J["J_CHI_ra"]
    cero = np.zeros((T, T))
    modelos = {
        "rank": (params["beta"], cero, -np.linalg.solve(I - L, I) / params["gamma"], cero, cero, 1.0),
        "hank_1_activo": (
            h1.beta,
            h1.jacobian_c_y,
            h1.jacobian_c_r,
            cero,
            cero,
            h1.steady_state_consumption,
        ),
        "hank_2_activos": (h2.beta, c2y, c2r, chiy, chir, h2.C_ss),
    }
    salida = {}
    for nombre, (beta, Jcy, Jcr, Jchiy, Jchir, css) in modelos.items():
        Kpi = params["kappa"] * np.linalg.solve(I - beta * L, I)
        Mr = (params["phi_pi"] * I - L) @ Kpi
        Jey, Jer = Jcy + Jchiy, Jcr + Jchir
        F = I - Jey - Jer @ Mr
        dy = np.linalg.solve(F, Jer @ innovacion)
        dr = Mr @ dy + innovacion
        dc = Jcy @ dy + Jcr @ dr
        comprobar(dy, dc + Jchiy @ dy + Jchir @ dr)
        impacto_pct = 100 * dc / css
        error = comprobar(impacto_pct, datos[nombre]["dC_pct"])
        salida[nombre] = dict(
            beta=beta,
            C_ee=css,
            K_pi=Kpi,
            M_r=Mr,
            J_C_Y=Jcy,
            J_C_r=Jcr,
            F=F,
            dY=dy,
            dC_pct=impacto_pct,
            error_consumo_pct=error,
        )
        if nombre != "rank":
            comprobar(100 * (Jcy @ dy) / css, datos[nombre]["indirecto_pct"])
            comprobar(100 * (Jcr @ dr) / css, datos[nombre]["directo_pct"])
        if nombre == "hank_2_activos":
            salida[nombre].update(
                {k: J[k] for k in ("J_C_rb", "J_C_ra", "J_CHI_Y", "J_CHI_rb", "J_CHI_ra")}
            )
    return dict(
        horizonte=T,
        columnas="fecha del impulso",
        filas="fecha de la respuesta",
        eta=innovacion,
        phi_pi=params["phi_pi"],
        kappa=params["kappa"],
        interpretacion_r_dos_activos="r_b líquido y r_a ilíquido, dr_a = 0.5 dr_b",
        modelos=salida,
    )


def main():
    datos_nk = json.loads((DATA / "b2_nk_hank_irfs.json").read_text())
    datos_ma = json.loads((DATA / "b2_labor_dmp_enoe.json").read_text())["merz_andolfatto"]
    margen, competitivo = modelos_reales(datos_ma)
    precios, simple, nk = precios_y_nk(datos_nk["nk_3eq"])
    resultados = dict(
        convencion="A E_t v(t+1) = B v(t) + D z(t), v(t)=(x(t-1), y(t)). "
        "x(t)=P x(t-1)+Q z(t), y(t)=R x(t-1)+S z(t). "
        "N ordena los procesos exógenos. Las unidades de las tasas nominales son trimestrales.",
        rbc_margen=margen,
        rbc_referencia=competitivo,
        calvo_rotemberg=precios,
        nk_sin_inercia=simple,
        nk_con_inercia=nk,
        zlb=piso(),
        dmp=dmp(),
        merz_andolfatto=merz(datos_ma),
        espacio_de_secuencias=secuencias(datos_nk),
    )
    destino = DATA / "b2_sistemas_lineales.json"
    destino.write_text(
        json.dumps(resultados, default=np.ndarray.tolist, ensure_ascii=False, allow_nan=False, indent=1)
        + "\n",
        encoding="utf-8",
    )
    print(destino)
    return resultados


if __name__ == "__main__":
    main()
