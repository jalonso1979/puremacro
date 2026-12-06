"""Calibración anual de las sendas de uno y dos capitales con datos de Estados Unidos."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.contrastes_empiricos_a1 import DATA, ROOT, panel_anual


OUT = (ROOT / "reviews/2026-12-03-slides2-noche/datos" if (ROOT / "Slides02mav.tex").exists()
       else ROOT / "outputs/slides2")


def activos(cuentas, columnas):
    def grupo(prefijo):
        x = cuentas[[f"{prefijo}_{a}" for a in columnas]].copy()
        x.columns = columnas
        return x

    inv, precio_i, acervo, volumen = (grupo(v) for v in ("I", "Ip", "K", "Kq"))
    peso = inv.div(inv.sum(axis=1), axis=0)
    dlog_p = ((peso + peso.shift()) / 2 * np.log(precio_i).diff()).sum(axis=1, min_count=len(columnas))
    precio_k = acervo / volumen
    apertura = (volumen.shift() * precio_k).sum(axis=1, min_count=len(columnas))
    flujo = inv.sum(axis=1)
    # Identidad de inventario a precios de t; incluye otros ajustes de volumen si los hay.
    desgaste = (apertura + flujo - acervo.sum(axis=1)) / apertura
    return pd.DataFrame({"dlog_p": dlog_p, "apertura": apertura, "inversion": flujo, "delta": desgaste})


def calibrar():
    cols = ["gdp", "gdp_real", "inv", "cons_hh", "cfc"]
    q = panel_anual("t01_blocks/y_oecd_ana.csv.gz", cols).xs("USA").loc[1995:2019].copy()
    k = pd.read_csv(DATA / "a2_euklems_usa_activos.csv", index_col="year")
    poblacion = pd.read_csv(DATA / "CNP16OV.csv", parse_dates=["observation_date"])
    anual = poblacion.groupby(poblacion.observation_date.dt.year).CNP16OV
    q["adultos_miles"] = anual.mean().where(anual.count() == 12)
    pwt = pd.read_csv(DATA / "t01_pwt110.csv.gz").query('code == "USA"').set_index("year")
    q["cuota_laboral"] = pwt.labsh
    q["horas_miles"] = k.H_EMP
    q["fraccion_tiempo"] = q.horas_miles / (q.adultos_miles * 365 * 16)
    k0 = k.Kq_GFCF.shift() * (k.K_GFCF / k.Kq_GFCF)
    q["kappa"] = k0 / q.gdp
    q["delta"] = q.cfc / k0
    q["crece_y"] = np.log(q.gdp_real).diff()
    q["crece_n"] = np.log(q.adultos_miles).diff()
    q["inversion_pib"] = q.inv / q.gdp
    q["consumo_hogar_pib"] = q.cons_hh / q.gdp
    for j, clases in (("s", ["OCon", "Rstruc"]), ("e", ["IT", "CT", "TraEq", "OMach"])):
        a = activos(k, clases)
        q[f"kappa_{j}"] = a.apertura / q.gdp
        q[f"delta_{j}"] = a.delta
        q[f"inversion_{j}"] = a.inversion / q.gdp
        q[f"dlog_p_{j}"] = a.dlog_p
    q["dlog_y_dos"] = np.log(q.gdp).diff() - q.dlog_p_s
    q["dlog_Q"] = q.dlog_p_s - q.dlog_p_e
    muestra = q.loc[1996:2019]
    if len(muestra) != 24 or muestra.isna().any().any() or not (muestra.fraccion_tiempo.between(0, 1)).all():
        raise ValueError("La calibración requiere 24 años completos y una fracción de tiempo factible.")
    m = muestra.mean()
    alpha = 1 - m.cuota_laboral
    h = m.fraccion_tiempo
    gy, gn = np.expm1(m.crece_y), np.expm1(m.crece_n)
    beta = (1 + gy) / (1 - m.delta + alpha / m.kappa)
    # La economía cerrada de un solo capital imputa el uso restante del producto al consumo.
    sc_uno = 1 - (gy + m.delta) * m.kappa
    gamma_uno = (1-alpha) * (1-h) / (h * sc_uno)
    gamma_hogar = (1-alpha) * (1-h) / (h * m.consumo_hogar_pib)
    uno = dict(alpha=alpha, g_y=gy, g_n=gn, delta=m.delta, kappa=m.kappa, beta=beta,
               h=h, gamma=gamma_uno, mu_consumo=1/(1+gamma_uno), gamma_hogar=gamma_hogar,
               mu_usando_consumo_hogar=1/(1+gamma_hogar), s_c=sc_uno, c_h_pib=m.consumo_hogar_pib,
               i_pib=m.inversion_pib)
    # Estructuras como numerario. Q es el precio de estructuras relativo al de equipo.
    gy, gq = np.expm1(m.dlog_y_dos), np.expm1(m.dlog_Q)
    ge = (1 + gy) * (1 + gq) - 1
    ks, ke, ds, de = m.kappa_s, m.kappa_e, m.delta_s, m.delta_e
    beta = (ks*(1+gy) + ke*(1+ge)) / (alpha + ks*(1-ds) + ke*(1-de))
    a_s, a_e = ks*((1+gy)/beta - 1+ds), ke*((1+ge)/beta - 1+de)
    si_s, si_e = (gy+ds)*ks, (ge+de)*ke
    sc = 1 - si_s - si_e
    gamma = (1-alpha)*(1-h)/(h*sc)
    ga = ((1+gy)/(1+gn))**(1-alpha)/(1+gq)**a_e - 1
    dos = dict(alpha_s=a_s, alpha_e=a_e, g_y=gy, g_e=ge, g_q=gq, g_a=ga, g_n=gn,
               kappa_s=ks, kappa_e=ke, delta_s=ds, delta_e=de, beta=beta, h=h, gamma=gamma,
               mu_consumo=1/(1+gamma), s_c=sc, i_s_modelo=si_s, i_e_modelo=si_e,
               i_s_datos=m.inversion_s, i_e_datos=m.inversion_e)
    if not (0 < uno["beta"] < 1 and 0 < beta < 1 and sc > 0 and np.isclose(a_s + a_e, alpha)):
        raise ValueError("Las condiciones de la senda no se cumplen.")
    return muestra, pd.Series(uno, name="un_capital"), pd.Series(dos, name="dos_capitales")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, default=OUT)
    dest = parser.parse_args().salida
    dest.mkdir(parents=True, exist_ok=True)
    muestra, uno, dos = calibrar()
    muestra.to_csv(dest / "eua_momentos_anuales.csv")
    pd.concat([uno, dos], axis=1).rename_axis("parametro").to_csv(dest / "eua_calibracion_scb.csv")
