"""Reproducir las tablas laborales de Slides07mav, con la versión del curso.

Desde MAV: python scripts/momentos_trabajo_b1.py
Fuentes BEA/BLS vía FRED (ID en el encabezado de cada CSV) y OCDE QNA.
b1_empleo_horas_bls.csv reproduce las observaciones mensuales 1995–2025 de
https://fred.stlouisfed.org/data/CES0500000006 y https://fred.stlouisfed.org/data/AWHI
revisadas por BLS el 06-11-2026 y consultadas el 25-11-2026.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.filters.hp_filter import hpfilter


BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "notebooks" / "data_curso"


def hamilton(serie):
    """Residuo de y_t sobre constante e y_(t-8), ..., y_(t-11)."""
    lags = pd.concat([serie.shift(j) for j in range(8, 12)], axis=1).dropna()
    X = np.column_stack((np.ones(len(lags)), lags))
    y = serie.loc[lags.index]
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


def momentos_datos():
    """Momentos de EUA 1948T1–2019T4 desagregando horas totales H, empleo E y jornada h=H/E.

    H (HOANBS) y E (PRS85006013) cubren el mismo sector empresarial no agrícola del BLS:
    h=H/E es la jornada media por ocupado y coincide con PRS85006023 salvo redondeo.
    """
    series = {}
    for code in ("GDPC1", "PCECC96", "GPDIC1", "CNP16OV", "HOANBS", "PRS85006013", "PRS85006023", "OPHNFB"):
        s = pd.read_csv(DATA / f"{code}.csv", index_col=0, parse_dates=[0])[code]
        series[code] = s.resample("QS").mean()
    d = pd.DataFrame(series).loc["1948":"2019"]
    x = np.log(d[["GDPC1", "PCECC96", "GPDIC1", "HOANBS", "PRS85006013"]].div(d.CNP16OV, axis=0))
    x["jornada"] = np.log(d.HOANBS / d.PRS85006013)
    np.testing.assert_allclose(x.jornada.diff().iloc[1:], np.log(d.PRS85006023).diff().iloc[1:], atol=5e-5)
    x["OPHNFB"] = np.log(d.OPHNFB)
    rows = []
    for name, filt in (
        ("HP(1600)", lambda s: hpfilter(s, 1600)[0]),
        ("HP(6400)", lambda s: hpfilter(s, 6400)[0]),
        ("Hamilton(8,4)", hamilton),
    ):
        c = x.apply(filt).dropna()
        sy = c.GDPC1.std()
        rows.append(
            dict(
                filtro=name,
                N=len(c),
                sd_y=100 * sy,
                c_y=c.PCECC96.std() / sy,
                i_y=c.GPDIC1.std() / sy,
                H_y=c.HOANBS.std() / sy,
                E_y=c.PRS85006013.std() / sy,
                h_y=c.jornada.std() / sy,
                corr_H_prod=c.HOANBS.corr(c.OPHNFB),
            )
        )
    return pd.DataFrame(rows)


def margenes(ultimo=2019):
    """Cuotas de varianza, mínimo de 40 cambios entre trimestres contiguos."""
    d = pd.read_csv(DATA / "qna_mercado_laboral.csv", parse_dates=["date"])
    qna = d.loc[d.code != "USA", ["date", "code", "hours", "emp"]]
    bls = pd.read_csv(DATA / "b1_empleo_horas_bls.csv", index_col="date", parse_dates=True)
    bls = bls.resample("QS").mean().rename(columns={"AWHI": "hours", "CES0500000006": "emp"})
    sample = pd.concat([qna, bls.assign(code="USA").reset_index()])
    rows = []
    for code, g in sample.groupby("code"):
        x = g.set_index("date")[["hours", "emp"]].sort_index().asfreq("QS")
        x = x.loc["1995":str(ultimo)]
        dlog = np.log(x.where(x > 0)).diff().dropna()
        if len(dlog) < 40:
            continue
        H, E = dlog["hours"], dlog["emp"]
        h = H - E
        v = H.var()
        rows.append(
            dict(
                code=code,
                n=len(H),
                inicio=H.index[0],
                fin=H.index[-1],
                sd_E=100 * E.std(),
                sd_h=100 * h.std(),
                sd_H=100 * H.std(),
                corr_Eh=E.corr(h),
                sh_ext=E.var() / v,
                sh_int=h.var() / v,
                sh_cov=2 * E.cov(h) / v,
            )
        )
    result = pd.DataFrame(rows)
    if not np.allclose(result[["sh_ext", "sh_int", "sh_cov"]].sum(axis=1), 1.0):
        raise ArithmeticError("La descomposición de la varianza no cierra.")
    return result


def momentos_rbc_hamilton(n_sim=100_000, seed=42):
    """Calcula los momentos de rbc_canonico.mod bajo el filtro de Hamilton(8,4)."""
    from puremacro.dsge import load_mod

    with np.errstate(divide="ignore", invalid="ignore"):
        m = load_mod(BASE / "modelos" / "rbc_canonico.mod")
    sim = m.simulate(n_sim, seed=seed)
    ss = m.steady_state
    df_sim = pd.DataFrame({v: np.log(float(ss[v]) + sim[v].to_numpy()) for v in ("y", "c", "i", "l", "w")})
    c_sim = df_sim.apply(hamilton).dropna()
    sy = c_sim["y"].std()
    return dict(
        modelo="RBC, Hamilton(8,4)",
        sd_y=100 * sy,
        c_y=c_sim["c"].std() / sy,
        i_y=c_sim["i"].std() / sy,
        H_y=c_sim["l"].std() / sy,
        E_y=np.nan,
        h_y=c_sim["l"].std() / sy,
        corr_H_prod=c_sim["l"].corr(hamilton(df_sim["y"] - df_sim["l"])),
    )


def momentos_modelos(hp=1600):
    from puremacro.dsge import load_mod

    rows = []
    ell, alpha, beta, delta = 0.33, 0.33, 0.99, 0.025
    ky = alpha / (1 / beta - 1 + delta)
    modelos = []
    for nombre, nu in (("RBC divisible (nu=1.5)", 1.5), ("RBC ocio log (nu=1)", 1.0), ("Hansen-Rogerson (nu=0)", 0.0)):
        mu = (1 - alpha) * (1 - ell) ** nu / (ell * (1 - delta * ky))
        modelos.append((nombre, "rbc_canonico", {"nu": nu, "mu": mu}))
    for nombre, se, sh, psi in (
        ("Cho-Cooley base (.5,2,0)", 0.5, 2.0, 0.0),
        ("Cho-Cooley semana cap. (.5,2,.33)", 0.5, 2.0, 0.33),
        ("Cho-Cooley empleo costoso (4,1,0)", 4.0, 1.0, 0.0),
        ("CC -> límite Hansen-Rogerson", 0.0, 1e5, 0.0),
        ("CC -> límite RBC divisible", 1e5, 1.5 * ell / (1 - ell), 0.0),
    ):
        modelos.append((nombre, "b1_cho_cooley", {"sigma_e": se, "sigma_h": sh, "psi": psi}))
    for nombre, psi in (("Labor hoarding (psi=0)", 0.0), ("Labor hoarding + semana cap. (.33)", 0.33)):
        modelos.append((nombre, "b1_labor_hoarding", {"psi": psi}))

    for nombre, archivo, parametros in modelos:
        with np.errstate(divide="ignore", invalid="ignore"):
            m = load_mod(BASE / "modelos" / f"{archivo}.mod", params=parametros)
        cov = m.theoretical_moments(hp_filter=hp, sigma={"e_a": 0.007}).covariance
        posibles = ("y", "c", "i", "l", "w", "n", "h", "s", "prod_obs")
        variables = [v for v in posibles if v in cov]
        ss = pd.Series(m.steady_state).loc[variables]
        logcov = cov.loc[variables, variables].div(ss, axis=0).div(ss, axis=1)
        sd = pd.Series(np.sqrt(np.maximum(0.0, np.diag(logcov))), index=variables)
        ir = 100 * m.irf("e_a", 1, size=0.007).iloc[0].loc[variables] / ss
        prod_var = "prod_obs" if "prod_obs" in variables else "w"
        row = dict(
            modelo=nombre,
            sd_y=100 * sd.y,
            c_y=sd.c / sd.y,
            i_y=sd.i / sd.y,
            H_y=sd.l / sd.y,
            E_y=(sd.n / sd.y) if "n" in variables else (sd.l / sd.y if "Hansen" in nombre else 0.0),
            h_y=(sd.h / sd.y) if "h" in variables else (0.0 if "Hansen" in nombre else sd.l / sd.y),
            s_y=(sd.s / sd.y) if "s" in variables else 0.0,
            corr_H_prod=logcov.loc["l", prod_var] / (sd.l * sd[prod_var]),
            imp_y=ir.y,
            imp_H=ir.l,
            imp_E=ir.n if "n" in variables else (ir.l if "Hansen" in nombre else 0.0),
            imp_h=ir.h if "h" in variables else (0.0 if "Hansen" in nombre else ir.l),
        )
        if archivo == "b1_cho_cooley" and parametros["sigma_h"] < 100 and parametros["sigma_e"] < 100:
            row.update(cuota_E=(sd.n / sd.l) ** 2, cuota_h=(sd.h / sd.l) ** 2)
            share = (1 + parametros["sigma_h"]) / (1 + parametros["sigma_h"] + parametros["sigma_e"])
            if not np.isclose(sd.n / sd.l, share, atol=3e-6):
                raise ArithmeticError("Las políticas no satisfacen la relación entre márgenes.")
        rows.append(row)
    return pd.DataFrame(rows)


def momentos_domesticos():
    from puremacro.dsge import load_mod

    filas = []
    parametros = {"chi": 0.51, "eta": 0.439, "s": 0.75, "v": -0.20}
    for nombre, params in (("base", {}), ("mayor sustitución", parametros)):
        m = load_mod(BASE / "modelos" / "b1_home_prod_ces.mod", params=params)
        cov = m.theoretical_moments(hp_filter=1600).covariance
        ss = m.steady_state
        fila = {"modelo": nombre}
        fila["sd_ym_pct"] = 100 * np.sqrt(cov.loc["ym", "ym"]) / ss.ym
        for var in ("cm", "l_m", "l_d", "itot"):
            fila[var] = np.sqrt(cov.loc[var, var] / cov.loc["ym", "ym"]) * ss["ym"] / ss[var]
        fila["corr_mercado_hogar"] = cov.loc["l_m", "l_d"] / np.sqrt(cov.loc["l_m", "l_m"] * cov.loc["l_d", "l_d"])
        fila["corr_horas_productividad"] = cov.loc["l_m", "w"] / np.sqrt(cov.loc["l_m", "l_m"] * cov.loc["w", "w"])
        respuesta = m.irf("e_m", 1, size=0.007).iloc[0]
        fila["horas_hogar_por_hora_mercado"] = respuesta.l_d / respuesta.l_m
        fila["horas_mercado_EE"], fila["horas_hogar_EE"] = ss.l_m, ss.l_d
        filas.append(fila)
    return pd.DataFrame(filas)


if __name__ == "__main__":
    print("=== Datos EUA 1948-2019 ===")
    print(momentos_datos().round(4).to_string(index=False))
    print("\n=== RBC, Hamilton(8,4) ===")
    print(pd.Series(momentos_rbc_hamilton()).to_string())
    print("\n=== Modelos, HP(1600) ===")
    print(momentos_modelos().round(4).to_string(index=False))
    print("\n=== RBC, HP(6400) ===")
    print(momentos_modelos(hp=6400).query("modelo == 'RBC divisible (nu=1.5)'").round(4).to_string(index=False))
    print("\n=== Producción doméstica (b1_home_prod_ces.mod) ===")
    print(momentos_domesticos().round(4).to_string(index=False))
    for year in (2019, 2025):
        print(f"\n=== Márgenes OCDE hasta {year} ===")
        print(margenes(year).to_string(index=False, float_format="{:.4f}".format))
