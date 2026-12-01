"""Reproduce los momentos de capital de Slides07mav, verifica sus IRF y evalúa incertidumbre/GARCH.

Desde MAV, con las dependencias del curso: python scripts/momentos_capital_b1.py
"""
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from puremacro.dsge import load_mod
from scipy.optimize import least_squares
from statsmodels.tsa.filters.hp_filter import hpfilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def calibracion_conjunta():
    """Ajuste de tres momentos de EUA, 1995T1–2019T4, con igual peso logarítmico y evaluación extendida."""
    data = ROOT / "notebooks" / "data_curso"
    qna = pd.read_csv(data / "qna_gasto.csv", parse_dates=["date"])
    qna = qna.loc[qna.code == "USA"].set_index("date").sort_index().loc["1995":"2019"]
    hoanbs = pd.read_csv(data / "HOANBS.csv", index_col=0, parse_dates=[0])["HOANBS"].resample("QS").mean().reindex(qna.index)
    cnp = pd.read_csv(data / "CNP16OV.csv", index_col=0, parse_dates=[0])["CNP16OV"].resample("QS").mean().reindex(qna.index)
    oph = pd.read_csv(data / "OPHNFB.csv", index_col=0, parse_dates=[0])["OPHNFB"].resample("QS").mean().reindex(qna.index)

    def industria(codigo):
        serie = pd.read_csv(data / f"{codigo}.csv", index_col=0, parse_dates=[0])[codigo]
        return serie.resample("QS").mean().reindex(qna.index)

    def ciclo_hp(serie):
        if len(serie) != 100 or serie.isna().any() or (serie <= 0).any():
            raise ValueError("Se requieren 100 trimestres completos y positivos.")
        return hpfilter(100 * np.log(serie), 1600)[0]

    cy = ciclo_hp(qna.gdp / qna.gdp_defl)
    ci = ciclo_hp(qna.inv / qna.inv_defl)
    cc = ciclo_hp(qna.cons_hh / qna.cons_hh_defl)
    ch = ciclo_hp(hoanbs / cnp)
    cp = ciclo_hp(oph)
    cu = ciclo_hp(industria("TCU"))
    cind = ciclo_hp(industria("INDPRO"))

    sy = cy.std()
    datos = pd.Series({
        "Y": sy,
        "I/Y": ci.std() / sy,
        "u/Y": cu.std() / cind.std(),
        "C/Y": cc.std() / sy,
        "H/Y": ch.std() / sy,
        "corr(H,Y/H)": ch.corr(cp),
        "corr(C,Y)": cc.corr(cy),
        "corr(I,Y)": ci.corr(cy),
        "corr(u,Y)": cu.corr(cind),
        "ACF1(Y)": cy.autocorr(1),
    })

    # Precio del equipo relativo al consumo. Retirar la tendencia secular antes del AR(1).
    z = -np.log(qna.inv_equip_defl / qna.cons_hh_defl).to_numpy()
    t = np.arange(len(z))
    z -= np.polyval(np.polyfit(t, z, 1), t)
    X = np.column_stack((np.ones(len(z) - 1), z[:-1]))
    intercepto, rho_i = np.linalg.lstsq(X, z[1:], rcond=None)[0]
    sigma_i = np.linalg.norm(z[1:] - intercepto - rho_i * z[:-1]) / np.sqrt(len(z) - 3)
    ruta = ROOT / "modelos" / "b1_cap_adj.mod"

    def evaluar(x, uso=1):
        psi, phi, sigma_pct = x
        m = load_mod(
            ruta,
            params={"uso_variable": uso, "psi_u": psi, "phi_k": phi, "rho_i": rho_i},
            shock_cov=np.diag(np.square([sigma_pct / 100, sigma_i])),
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"forecast-error variance is zero for (xi@|u@)")
            tm = m.theoretical_moments(hp_filter=1600, lags=1, fevd_horizons=(1,))
        cov = tm.covariance
        cov1 = tm.autocorr_matrices[0]
        nombres = ["y", "i", "u", "c", "l"]
        ss = m.steady_state[nombres].to_numpy()
        lcov = cov.loc[nombres, nombres].to_numpy() / np.outer(ss, ss)
        sd = np.sqrt(np.maximum(0.0, np.diag(lcov)))
        var_prod = lcov[0, 0] + lcov[4, 4] - 2.0 * lcov[0, 4]
        corr_hl = (lcov[0, 4] - lcov[4, 4]) / (sd[4] * np.sqrt(var_prod))
        corr_cy = lcov[3, 0] / (sd[3] * sd[0])
        corr_iy = lcov[1, 0] / (sd[1] * sd[0])
        corr_uy = (lcov[2, 0] / (sd[2] * sd[0])) if sd[2] > 1e-12 else np.nan
        acf1_y = float(cov1.loc["y", "y"])
        razones = pd.Series(
            [100 * sd[0], sd[1] / sd[0], sd[2] / sd[0], sd[3] / sd[0], sd[4] / sd[0], corr_hl, corr_cy, corr_iy, corr_uy, acf1_y],
            index=datos.index,
        )
        return m, razones

    psi_min = (1 / 0.99 - 1) / 0.025

    def residuos(x):
        return np.log(evaluar(x)[1].iloc[:3] / datos.iloc[:3])

    ajuste = least_squares(
        residuos, [1, 5, 0.5], bounds=([psi_min, 0, 0.001], [np.inf] * 3), diff_step=1e-4, ftol=1e-10, xtol=1e-10
    )
    if not ajuste.success:
        raise RuntimeError(ajuste.message)
    psi, phi, sigma_pct = ajuste.x
    conjunto, moments = evaluar(ajuste.x)
    fijo, mfijo = evaluar(ajuste.x, uso=0)
    return (
        conjunto,
        fijo,
        pd.concat({"Datos": datos, "Con uso": moments, "Uso fijo": mfijo}, axis=1),
        {"psi_u": psi, "phi_k": phi, "rho_i": rho_i, "e_a": sigma_pct / 100, "e_i": sigma_i},
    )


def irreversibilidad_conjunta(modelo, parametros):
    """Mismo equilibrio, con i=0 en el régimen restringido. Comprueba KKT en niveles."""
    from puremacro.dsge import OccBinConstraint, build_dynare, parse_mod, solve_occbin

    parsed = parse_mod((ROOT / "modelos/b1_cap_adj.mod").read_text())
    p = {
        **parsed["params"],
        **{k: parametros[k] for k in ("psi_u", "phi_k", "rho_i")},
        "uso_variable": 1.0,
        "bind_irr": 1.0,
    }
    cons = build_dynare(
        parsed["equations"],
        variables=parsed["variables"],
        shocks=parsed["shocks"],
        params=p,
        steady_state=modelo.steady_state,
        check_steady_state=False,
        strict=False,
        allow_singular=True,
    )
    i_ss = modelo.steady_state.i
    piso = OccBinConstraint(
        variable="i", threshold=-i_ss, operator="<", relax_variable="xi", relax_threshold=0.0, relax_operator="<"
    )
    respuesta = modelo.irf("e_a", 119, size=1.0)["i"].to_numpy() / i_ss
    umbral = 1.0 / respuesta.max()
    resultados = {}
    for nombre, choque in (("usual", -parametros["e_a"]), ("tensión", -1.20 * umbral)):
        sol = solve_occbin(modelo, cons, piso, shock_sequence=[choque, 0.0], horizon=120)
        i = sol.path.i.to_numpy() + i_ss
        xi = sol.path.xi.to_numpy()
        if not sol.converged or min(i) < -1e-8 or min(xi) < -1e-8 or max(abs(i * xi)) > 1e-8:
            raise ArithmeticError("OccBin incumple convergencia o complementariedad.")
        resultados[nombre] = (choque, sol, np.count_nonzero(xi > 1e-8))
    return umbral, resultados


def incertidumbre_garch_y_dsge():
    """Estima GARCH(1,1) en PTF de Fernald y evalúa choques de incertidumbre a orden 3."""
    from arch import arch_model

    fer = pd.read_csv(ROOT / "notebooks/data_curso/fernald_tfp.csv", parse_dates=["date"]).set_index("date")
    garch_rows = []
    series_garch = {}
    for fin_label, fin in (("1947-2019", "2019-12-31"), ("1947-2026", "2026-01-01")):
        for col in ("dtfp", "dtfp_util"):
            s = fer.loc[:fin, col].dropna()
            am = arch_model(s, mean="AR", lags=1, vol="GARCH", p=1, q=1, dist="normal")
            res = am.fit(disp="off")
            garch_rows.append({
                "muestra": fin_label,
                "serie": col,
                "N": len(s),
                "omega": float(res.params["omega"]),
                "alpha": float(res.params["alpha[1]"]),
                "beta": float(res.params["beta[1]"]),
                "persistencia": float(res.params["alpha[1]"] + res.params["beta[1]"]),
                "pval_alpha": float(res.pvalues["alpha[1]"]),
            })
            if fin_label == "1947-2026":
                series_garch[col] = res.conditional_volatility

    # Modelo CEE a orden 3 con volatilidad estocástica
    m_unc = load_mod(ROOT / "modelos/b1_inv_adj_unc.mod")
    # Choque de incertidumbre de +2 d.e. (v salta en 0.70, ~duplica sigma_a)
    salto_v = np.log(2.0) / float(m_unc.params["sigma_v"])
    gv = m_unc.girf("e_v", size=salto_v, horizon=16)
    ss = m_unc.steady_state
    girf_pct = pd.DataFrame({var: 100.0 * gv[var] / float(ss[var]) for var in ("y", "c", "i", "l", "q")})

    # Momentos incondicionales de orden 3 con y sin volatilidad estocástica
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tm_full = m_unc.theoretical_moments(lags=0, fevd_horizons=(1, 8))
        m_no_v = load_mod(ROOT / "modelos/b1_inv_adj_unc.mod", params={"sigma_v": 0.0})
        tm_no = m_no_v.theoretical_moments(lags=0, fevd_horizons=(1, 8))

    var_comp = {
        var: {
            "sd_con_sv_pct": 100.0 * np.sqrt(float(tm_full.covariance.loc[var, var])) / float(ss[var]),
            "sd_sin_sv_pct": 100.0 * np.sqrt(float(tm_no.covariance.loc[var, var])) / float(ss[var]),
            "fevd_orden1_ev": float(tm_full.fevd.loc[(var, 8), "e_v"]),
        }
        for var in ("y", "c", "i", "l")
    }
    return pd.DataFrame(garch_rows), series_garch, girf_pct, pd.DataFrame(var_comp).T


def momentos(modelo, choque):
    sigmas = {nombre: 0.007 if nombre == choque else 0.0 for nombre in modelo.shocks}
    niveles = ["y", "l", "c", "i"]
    if "u" in modelo.steady_state.index:
        niveles.append("u")
    ee = modelo.steady_state[niveles]
    cov = (
        modelo.theoretical_moments(sigma=sigmas, hp_filter=1600, lags=0, fevd_horizons=(1,))
        .covariance.loc[niveles, niveles]
        .div(ee, axis=0)
        .div(ee, axis=1)
    )
    sd = pd.Series(np.sqrt(np.diag(cov)), index=niveles)
    var_prod = cov.loc["y", "y"] + cov.loc["l", "l"] - 2 * cov.loc["y", "l"]
    corr = (cov.loc["y", "l"] - cov.loc["l", "l"]) / (sd["l"] * np.sqrt(var_prod))
    return {
        "sdY (%)": 100 * sd["y"],
        "sdH/sdY": sd["l"] / sd["y"],
        "corr(H,Y/H)": corr,
        "sdC/sdY": sd["c"] / sd["y"],
        "sdI/sdY": sd["i"] / sd["y"],
        "sdu/sdY": sd.get("u", np.nan) / sd["y"],
    }


def verificar_curvas(tipo, parametro, modelo):
    """Compara la linealización manual de cada caso anidado con el Jacobiano del .mod."""
    import figuras_curso as figuras

    if tipo == "var_util":
        sol, base = figuras._b1_varutil_klein(figuras._b1_base()["R"] * parametro)
        grafica = figuras._b1_irf_varutil(sol, base)
    elif tipo == "cap_adj":
        sol, base = figuras._b1_capital_adj_klein(parametro)
        grafica = figuras._b1_irf_q(sol, base, ("c", "l", "i", "q"))
    else:
        sol, base = figuras._b1_invest_adj_klein(parametro)
        grafica = figuras._b1_irf_q(sol, base, ("c", "q", "i", "l"))
    H = len(grafica["y"])
    niveles = modelo.irf("e_a", H, size=figuras._B1_SIG_A)
    ee = modelo.steady_state
    for nombre, serie in grafica.items():
        if nombre == "a":
            referencia = niveles.a
        elif nombre == "k":
            referencia = niveles.k.shift(1, fill_value=0) / ee.k
        elif nombre == "r" and tipo == "var_util":
            referencia = -niveles.deltau + ee.rk * niveles.u + ee.u * niveles.rk
        elif nombre == "r":
            referencia = niveles.c.diff().shift(-1) / (ee.c * base["beta"])
        else:
            referencia = niveles[nombre] / ee[nombre]
        np.testing.assert_allclose(serie, referencia.iloc[:H], atol=3e-8, rtol=1e-7, err_msg=f"{tipo} ({parametro}), {nombre}")


def main():
    filas = {}
    casos = [
        ("var_util", "psi_u", [1.0, 0.4040404, 0.33]),
        ("cap_adj", "phi_k", [0.0, 2.0, 4.0]),
        ("inv_adj", "phi_i", [0.0, 2.0, 2.5, 4.0]),
    ]
    for tipo, nombre, valores in casos:
        for valor in valores:
            modelo = load_mod(ROOT / "modelos" / f"b1_{tipo}.mod", params={nombre: valor})
            verificar_curvas(tipo, valor, modelo)
            filas[f"{tipo}, {nombre}={valor:g}, PTF"] = momentos(modelo, "e_a")
            if tipo == "cap_adj" and valor == 2:
                filas["cap_adj, phi_k=2, IST"] = momentos(modelo, "e_i")
    print(pd.DataFrame.from_dict(filas, orient="index").round(3).to_string())
    conjunto, fijo, cuadro, params = calibracion_conjunta()
    print("\nCalibración conjunta de EUA", params, cuadro.round(4), sep="\n")
    garch_df, _, girf_pct, var_comp = incertidumbre_garch_y_dsge()
    print("\nGARCH(1,1) Fernald PTF:", garch_df.round(4).to_string(index=False), sep="\n")
    print("\nGIRF ante choque de incertidumbre (+2 d.e. => 2x volatilidad):", girf_pct.iloc[[0, 1, 4, 8]].round(5), sep="\n")
    print("\nComparación de volatilidad orden 3 (con SV vs sin SV):", var_comp.round(4), sep="\n")


if __name__ == "__main__":
    main()
