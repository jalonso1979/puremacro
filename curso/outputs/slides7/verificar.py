"""Mazos 4, 6 y 7. Ejecutar desde MAV con PYTHONPATH=. y el entorno del curso."""

from dataclasses import replace
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from puremacro.dsge import load_mod
from scripts.ciclos_rbc_a4 import _solve_rbc_klein, anclas_monetarias, klein_solve
from scripts.ciclos_ks_participacion_a6 import momentos, secuencia
from scripts.portafolio_estacionario_usa_a6 import Calibracion, malla

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
DATA = ROOT / "notebooks/data_curso"


def bloques(
    modelo,
    alpha=0.33,
    beta=0.99,
    delta=0.025,
    rho=0.95,
    sigma_e=0.5,
    sigma_h=2.0,
    psi=0.0,
    nu=1.0,
    ell=1 / 3,
    psi_u=1.0,
    phi_i=2.5,
):
    """A E v(+1) = B v + D a. Las columnas conservan el orden de las láminas."""
    b = 1 - alpha
    rk = 1 / beta - 1 + delta
    ky, phi = alpha / rk, beta * rk
    sc, chi = 1 - delta * ky, alpha + nu * ell / (1 - ell)
    j = (1 - delta) * ky + alpha
    if modelo == "RBC":
        A = [[ky, 0, 0], [phi * b, 1, -phi * b], [0, 0, 0]]
        B = [[j, -sc, b], [0, 1, 0], [alpha, -1, -chi]]
        D = [1, phi * rho, 1]
        estados, nombres = 1, ["k", "c", "l"]
    elif modelo == "Cho-Cooley":
        A = [[ky, 0, 0, 0], [phi * b, 1, -phi * b, -phi * (b + psi)], [0] * 4, [0] * 4]
        B = [
            [j, -sc, b, b + psi],
            [0, 1, 0, 0],
            [alpha, -1, -alpha, psi - alpha - sigma_h],
            [0, 0, sigma_e, -(1 + sigma_h)],
        ]
        D = [1, phi * rho, 1, 0]
        estados, nombres = 1, ["k", "c", "n", "h"]
    elif modelo == "Utilizacion":
        A = [[ky, 0, 0, 0], [phi * b, 1, -phi * b, phi * b], [0] * 4, [0] * 4]
        B = [
            [j, -sc, b, 0],
            [0, 1, 0, 0],
            [alpha, -1, -chi, alpha],
            [-b, 0, b, -(psi_u + b)],
        ]
        D = [1, phi * rho, 1, 1]
        estados, nombres = 1, ["k", "c", "l", "u"]
    elif modelo == "CEE":
        A = [
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0] * 6,
            [0] * 6,
            [phi * b, 0, 1, -phi * b, -(1 - phi), 0],
            [0, 0, 0, 0, 0, beta * phi_i],
        ]
        B = [
            [1 - delta, 0, 0, 0, 0, delta],
            [0, 0, 0, 0, 0, 1],
            [alpha, 0, -sc, b, 0, -(1 - sc)],
            [alpha, 0, -1, -chi, 0, 0],
            [0, 0, 1, 0, -1, 0],
            [0, -phi_i, 0, 0, -1, phi_i * (1 + beta)],
        ]
        D = [0, 0, 1, 1, phi * rho, 0]
        estados, nombres = 2, ["k", "i", "c", "l", "q", "i"]
    else:
        raise ValueError(modelo)
    return np.array(A), np.array(B), np.array(D)[:, None], estados, nombres


def resolver(A, B, D, n, rho):
    """Soluciones independientes por Schur y por igualación de coeficientes."""
    # Exógena entre stocks y controles. A_dyn/B_dyn contienen todas las filas de equilibrio.
    N = np.atleast_2d(rho)
    nz = N.shape[0]
    assert N.shape == (nz, nz) and D.shape == (len(A), nz)
    A_dyn = np.column_stack((A[:, :n], np.zeros_like(D), A[:, n:]))
    B_dyn = np.column_stack((B[:, :n], D, B[:, n:]))
    proceso = np.eye(nz, len(A) + nz, k=n)
    ak, bk = np.vstack((A_dyn, proceso)), np.vstack((B_dyn, N @ proceso))
    klein = klein_solve(ak, bk, n_pre=n + nz, strict=False)
    assert klein.eu == (1, 1)
    m = len(A) - n

    def residuos(coefs):
        regla = coefs.reshape(n + m, n + nz)
        P, Q = regla[:n, :n], regla[:n, n:]
        R, S = regla[n:, :n], regla[n:, n:]
        T = np.vstack((np.eye(n), R))
        U = np.vstack((np.zeros((n, nz)), S))
        return np.column_stack(
            (A @ T @ P - B @ T, A @ (T @ Q + U @ N) - B @ U - D)
        ).ravel()

    # Inicio ajeno a QZ; se selecciona una raíz estable y se verifican los residuos.
    start = np.zeros((n + m, n + nz))
    start[:n, :n] = 0.7 * np.eye(n)
    for coef_control in (0.0, 0.3, -0.3):
        start[n:, :n] = coef_control
        uc = least_squares(
            residuos, start.ravel(), gtol=1e-14, ftol=1e-14, xtol=1e-14, max_nfev=2500
        )
        u = uc.x.reshape(n + m, n + nz)
        if (
            max(abs(np.linalg.eigvals(u[:n, :n]))) < 1
            and max(abs(residuos(uc.x))) < 2e-9
        ):
            break
    else:
        raise ArithmeticError(
            "La igualación de coeficientes no recuperó una raíz estable."
        )
    np.testing.assert_allclose(u, np.vstack((klein.G[:n], klein.F)), atol=2e-9)
    return u


def verificar_modelos():
    archivos = {
        "RBC": "rbc_canonico",
        "Cho-Cooley": "b1_cho_cooley",
        "Utilizacion": "b1_var_util",
        "CEE": "b1_inv_adj",
    }
    todas = {}
    for modelo, archivo in archivos.items():
        A, B, D, n, nombres = bloques(modelo)
        u = resolver(A, B, D, n, 0.95)
        parametros = {}
        if modelo == "RBC":
            alpha, beta, delta, ell = 0.33, 0.99, 0.025, 1 / 3
            sc = 1 - delta * alpha / (1 / beta - 1 + delta)
            parametros = {"nu": 1.0, "mu": (1 - alpha) * (1 - ell) / (ell * sc)}
        m = load_mod(ROOT / "modelos" / f"{archivo}.mod", params=parametros)
        ref = m.irf("e_a", 17, size=0.007)
        x = np.zeros(n)
        camino = []
        for h in range(17):
            fila = u @ np.r_[x, 0.007 * 0.95**h]
            esperado = np.array([ref[v].iloc[h] / m.steady_state[v] for v in nombres])
            np.testing.assert_allclose(fila, esperado, atol=3e-7)
            camino.append(fila.tolist())
            x = fila[:n]
        todas[modelo] = dict(
            variables=nombres,
            n_stocks=n,
            rho=0.95,
            A=A.tolist(),
            B=B.tolist(),
            D=D.tolist(),
            reglas=u.tolist(),
            irf_07=camino,
        )
        print(modelo, np.round(u, 4).tolist(), flush=True)
    return todas


def extensiones():
    """Comprueba la normalización del impuesto y la raíz estable en la economía de dotación."""
    alpha, beta, delta, tasa, sg = 0.33, 0.99, 0.025, 0.25, 0.15
    tasas = np.array([0.6573, 0.8685, 0.9, 0.9])
    sol, ss = _solve_rbc_klein(rho_a=tasas[0], rho_q=tasas[1], tau_ss=tasa, gy_ss=sg)
    ky, sc, si = ss["ky"], ss["cy"], ss["iy"]
    phi, b = 1 - beta * (1 - delta), 1 - alpha
    A = np.array([[ky, 0, 0], [phi * b, 1, -phi * b], [0, 0, 0]])
    B = np.array([[(1 - delta) * ky + alpha, -sc, b], [0, 1, 0], [alpha, -1, -0.83]])
    D = np.array(
        [
            [1, si, 0, -sg],
            [phi * tasas[0], 1 - beta * (1 - delta) * tasas[1], -phi * tasas[2], 0],
            [1, 0, -1, 0],
        ]
    )
    fiscal = resolver(A, B, D, 1, np.diag(tasas))
    # El código del curso expresa el impuesto en puntos de tasa; la lámina usa (tau-taubar)/(1-taubar).
    referencia = np.vstack((sol.G[0], sol.F))
    referencia[:, 3] *= 1 - tasa
    np.testing.assert_allclose(fiscal, referencia, atol=2e-9)
    interes, prima, sigma, deuda, rho = 0.04, 0.025, 2.0, 0.4, 0.8
    m = 1 + interes + prima * deuda
    omega = (1 - interes * deuda) * prima / (sigma * (1 + interes))
    dotacion = resolver(
        np.array([[1.0, 0], [-omega, 1]]),
        np.array([[m, 1], [0, 1.0]]),
        np.array([[-1.0], [0.0]]),
        1,
        rho,
    )
    (P, Q), (R, S) = dotacion
    np.testing.assert_allclose(
        [
            P - m - R,
            Q - S + 1,
            R * (P - 1) - omega * P,
            R * Q + (rho - 1) * S - omega * Q,
        ],
        0,
        atol=1e-10,
    )
    return {
        "Fiscal cuatro choques": {
            "variables": ["k", "c", "l"],
            "exogenas": ["a", "q", "T_tau", "g"],
            "A": A.tolist(),
            "B": B.tolist(),
            "D": D.tolist(),
            "N": np.diag(tasas).tolist(),
            "reglas": fiscal.tolist(),
        },
        "Dotación y deuda": {
            "variables": ["d", "c"],
            "r_estrella": interes,
            "eta": prima,
            "d_y": deuda,
            "sigma": sigma,
            "rho": rho,
            "reglas": dotacion.tolist(),
        },
    }


def efectivo():
    anclas = anclas_monetarias()
    alpha, delta, nu, sigma, rho = 0.33, 0.025, 1.5, 2.0, 0.8
    d = anclas["beta"] * (1 - delta)
    phi, b, chi = 1 - d, 1 - alpha, alpha + nu / 2
    resultados = {}
    for cash_i in (0, 1):
        modelo = load_mod(
            ROOT / "modelos/a4_rbc_cia.mod", params={"cash_i": cash_i, **anclas}
        )
        ss = modelo.steady_state
        ky, sc = ss.k / ss.y, ss.c / ss.y
        j = (1 - delta) * ky + alpha
        if cash_i == 0:
            A = [[ky, 0, 0], [0, 1 - sigma, 0], [-phi - d * alpha, 0, chi + phi * b]]
            B = [[j, -sc, b], [-alpha, 1, chi], [-alpha, 0, chi]]
        else:
            A = [[ky, 0, 0], [alpha, -sigma, b], [-phi, -d * sigma, phi * (chi + b)]]
            B = [[j, -sc, b], [0, 0, chi + b], [0, -sigma, 0]]
        D = np.array([[0.0], [rho], [0.0]])
        u = resolver(np.array(A), np.array(B), D, 1, rho)
        ref = modelo.irf("e_m", 17, size=0.01)
        capital = 0.0
        for h in range(17):
            camino = u @ [capital, 0.01 * rho**h]
            capital = camino[0]
            filas = ["k", "c", "l"]
            np.testing.assert_allclose(
                camino, ref[filas].iloc[h] / ss[filas], atol=2e-8
            )
        resultados[f"CIA, efectivo en inversión={cash_i}"] = {
            "variables": ["k", "c", "l"],
            "A": A,
            "B": B,
            "D": D.tolist(),
            "reglas": u.tolist(),
            **anclas,
        }
    return resultados


def cho_anual():
    ks = json.loads((DATA / "a6_ciclos_ks.json").read_text())
    datos = json.loads((DATA / "a6_ciclos_observados_eeuu.json").read_text())[
        "momentos"
    ]
    p = Calibracion.desde_datos()
    rho, sigma = ks["ptf_rho"], ks["ptf_sigma"]
    objetivo = (datos["E"]["de"] * datos["E"]["corr_y"]) / (
        datos["H"]["de"] * datos["H"]["corr_y"]
    )
    sh = 1 / ks["parametros"]["frisch"]
    se = (1 + sh) * (1 / objetivo - 1)
    metas = json.loads((DATA / "a6_programas_cinco_pib.json").read_text())[
        "calibracion_dos_cuentas"
    ]["objetivos"]
    e_ss = metas["empleo"]
    h_ss = metas["horas_ocupados"] / ks["parametros"]["horas_semana"]
    A, B, D, n, _ = bloques(
        "Cho-Cooley",
        alpha=p.alpha,
        beta=p.beta,
        delta=p.delta,
        rho=rho,
        sigma_e=se,
        sigma_h=sh,
    )
    u = resolver(A, B, D, n, rho)
    m = load_mod(
        ROOT / "modelos/b1_cho_cooley.mod",
        params=dict(
            alpha=p.alpha,
            beta=p.beta,
            delta=p.delta,
            rho_a=rho,
            n_ss=e_ss,
            h_ss=h_ss,
            sigma_e=se,
            sigma_h=sh,
            psi=0.0,
        ),
    )
    sol = m.irf("e_a", 1, size=0.01).iloc[0]
    ir = np.array([sol[v] / m.steady_state[v] for v in ["k", "c", "n", "h"]])
    np.testing.assert_allclose(u[:, -1] * 0.01, ir, atol=5e-8)
    cadena, prob = malla(3, 1, replace(p, rho=rho, sigma=sigma), nz=5)
    np.testing.assert_allclose(cadena.z, ks["Z"])
    log_ptf = np.log(cadena.z) - prob @ np.log(cadena.z)
    np.testing.assert_allclose(cadena.P @ log_ptf, rho * log_ptf, atol=1e-14)
    historia = secuencia(cadena.P, ks["validacion"] + 250, ks["semilla"] + 1)
    sc = 1 - p.delta * p.alpha / (1 / p.beta - 1 + p.delta)

    def trayectoria(ptf):
        capital = 0.0
        filas = []
        for a in ptf:
            siguiente, c, e, h = u @ np.array([capital, a])
            y = a + p.alpha * capital + (1 - p.alpha) * (e + h)
            i = (y - sc * c) / (1 - sc)
            filas.append([y, c, i, e + h, e, h])
            capital = siguiente
        return np.array(filas)

    mom = momentos(np.exp(trayectoria(log_ptf[historia])[250:]))
    # Con una regla lineal, aplicar la regla a la diferencia media de PTF
    # equivale a promediar las respuestas sobre las mismas parejas de historias.
    girf = json.loads((DATA / "a6_ks_irfs.json").read_text())
    irf = trayectoria(girf["Z_pct"])
    np.testing.assert_allclose(irf[:, 3] - irf[:, 4], irf[:, 5], atol=1e-14)
    for col, var in enumerate(["y", "c", "i", "l", "n", "h"]):
        np.testing.assert_allclose(
            irf[0, col], 100 * sol[var] / m.steady_state[var], atol=1e-6
        )
    tabla_irf = pd.DataFrame(irf, columns=["Y", "C", "I", "H", "E", "horas_ocupado"])
    tabla_irf.insert(0, "t", girf["t"])
    tabla_irf.to_csv(
        DATA / "a6_cho_cooley_anual_irfs.csv", index=False, float_format="%.9f"
    )
    assert abs(mom["E"]["de"] / mom["H"]["de"] - objetivo) < 1e-8
    rows = []
    rbc = ks["RBC"] | {
        "E": {"de": 0.0, "corr_y": None},
        "horas_ocupado": ks["RBC"]["H"],
    }
    for nombre, tabla in [
        ("EEUU", datos),
        ("HA", ks["HA"]),
        ("Cho-Cooley", mom),
        ("RBC", rbc),
    ]:
        for v in mom:
            r = tabla[v]
            rows.append(
                (
                    nombre,
                    v,
                    r["de"] / (tabla["Y"]["de"] if v != "Y" else 1),
                    r["corr_y"],
                )
            )
    pdf = pd.DataFrame(
        rows, columns=["modelo", "variable", "volatilidad", "correlacion"]
    )
    pdf.to_csv(OUT / "ciclos_anuales.csv", index=False, float_format="%.8f")
    print(
        "Cho-Cooley anual",
        objetivo,
        se,
        sh,
        pdf[pdf.modelo.eq("Cho-Cooley")].round(3).to_string(index=False),
    )
    return dict(
        fraccion_empleo=objetivo,
        sigma_e=se,
        sigma_h=sh,
        empleo=e_ss,
        jornada_semanal=h_ss * 80,
        beta=p.beta,
        alpha=p.alpha,
        delta=p.delta,
        rho=rho,
        sigma=sigma,
        reglas=u.tolist(),
    )


def agregado_fiscal():
    cuadros = json.loads((DATA / "a6_programas_cinco_pib.json").read_text())
    filas = []
    for tabla in cuadros["un_activo"] + sum(cuadros["dos_activos"].values(), []):
        res = tabla["resultados"]
        if "Quinto salarial" not in res:
            continue
        base = res["Sin programa"]["grupos_iniciales"]
        plan = res["Quinto salarial"]["grupos_iniciales"]
        for grupo in plan:
            a, b = base[grupo], plan[grupo]
            filas.append(
                [
                    1 if tabla["malla"][1] == 1 else 2,
                    tabla["impuesto"],
                    grupo,
                    100 * (b["compras"] / a["compras"] - 1),
                    100 * (b["renta_disponible"] / a["renta_disponible"] - 1),
                    b["horas"] - a["horas"],
                    b["empleo"] - a["empleo"],
                    b["cev"],
                ]
            )
    df = pd.DataFrame(
        filas,
        columns=[
            "cuentas",
            "impuesto",
            "grupo",
            "compras_pct",
            "renta_pct",
            "horas",
            "empleo_pp",
            "cev_pct",
        ],
    )
    assert len(df) == 20 and len(df[df.grupo.eq("Total")]) == 4
    df.to_csv(OUT / "patrimonio.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    matrices = verificar_modelos()
    matrices.update(extensiones())
    matrices.update(efectivo())
    matrices["Cho-Cooley anual"] = cho_anual()
    (OUT / "sistemas.json").write_text(json.dumps(matrices, indent=2) + "\n")
    agregado_fiscal()
