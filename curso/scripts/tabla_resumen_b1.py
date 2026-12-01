"""Consolida y verifica la tabla resumen de todos los mecanismos del Mazo 7 (Apéndice).

Desde MAV: python scripts/tabla_resumen_b1.py
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from puremacro.dsge import load_mod
from scripts.momentos_capital_b1 import calibracion_conjunta
from scripts.momentos_soe_b1 import momentos_paises
from scripts.momentos_tendencia_b1 import momentos_niveles
from scripts.momentos_trabajo_b1 import momentos_datos


def _momentos_modelo(m, sigmas=None, prod_var="w"):
    kw = {"hp_filter": 1600, "lags": 0}
    if sigmas is not None:
        kw["sigma"] = sigmas
    cov = m.theoretical_moments(**kw).covariance
    ss = m.steady_state
    cols = ["y", "c", "l", prod_var] + (["tby"] if "tby" in cov else [])
    sub = cov.loc[cols, cols]
    scales = np.r_[ss[["y", "c", "l", prod_var]].to_numpy(), 1.0] if "tby" in cols else ss[cols].to_numpy()
    lcov = sub.to_numpy() / np.outer(scales, scales)
    sd = np.sqrt(np.maximum(0.0, np.diag(lcov)))
    corr_hl = lcov[2, 3] / (sd[2] * sd[3])
    corr_tby = (lcov[4, 0] / (sd[4] * sd[0])) if "tby" in cols else np.nan
    return dict(
        H_Y=sd[2] / sd[0],
        corr_H_prod=corr_hl,
        C_Y=sd[1] / sd[0],
        corr_TBY_Y=corr_tby,
    )


def construir_tabla():
    filas = {}

    # Trabajo
    m_rbc = load_mod(ROOT / "modelos/rbc_canonico.mod")
    filas["RBC, nu=1.5, PTF neutral"] = _momentos_modelo(m_rbc, {"e_a": 0.007})

    m_cc = load_mod(ROOT / "modelos/b1_cho_cooley.mod")
    filas["Cho-Cooley, dos márgenes (.5, 2, 0)"] = _momentos_modelo(m_cc, {"e_a": 0.007})

    m_lh = load_mod(ROOT / "modelos/b1_labor_hoarding.mod", params={"psi": 0.33})
    filas["Labor hoarding + semana cap. (.33)"] = _momentos_modelo(m_lh, {"e_a": 0.007}, prod_var="prod_obs")

    # Capital
    m_vu = load_mod(ROOT / "modelos/b1_var_util.mod", params={"psi_u": 1.0})
    filas["Utilización variable, psi_u=1, PTF"] = _momentos_modelo(m_vu, {"e_a": 0.007})

    m_ca = load_mod(ROOT / "modelos/b1_cap_adj.mod", params={"phi_k": 2.0, "uso_variable": 0.0})
    filas["Uso fijo, ajuste capital phi_k=2, PTF"] = _momentos_modelo(m_ca, {"e_a": 0.007, "e_i": 0.0})
    filas["Uso fijo, ajuste capital phi_k=2, sólo IST"] = _momentos_modelo(m_ca, {"e_a": 0.0, "e_i": 0.007})

    conj, _, _, _ = calibracion_conjunta()
    filas["Uso e instalación conjunta (EUA), PTF + IST"] = _momentos_modelo(conj)

    m_ia = load_mod(ROOT / "modelos/b1_inv_adj.mod", params={"phi_i": 2.5})
    filas["Ajuste del flujo CEE, phi_I=2.5, PTF"] = _momentos_modelo(m_ia, {"e_a": 0.007})

    # SOE
    m_sgu = load_mod(ROOT / "modelos/b1_soe_sgu.mod")
    filas["SOE SGU calibrado (phi_k=5.3), PTF"] = _momentos_modelo(m_sgu)

    m_comp = load_mod(ROOT / "modelos/b1_soe_completo.mod")
    filas["SOE completo (fisco + spread + cap. trab.)"] = _momentos_modelo(m_comp)

    m_ag = load_mod(ROOT / "modelos/b1_soe_ag.mod")
    ag_niv = momentos_niveles(m_ag, {"e_z": 0.004, "e_g": 0.006})
    cov_ag = m_ag.theoretical_moments(hp_filter=1600, lags=0).covariance
    ss_ag = m_ag.steady_state
    sd_l_ag = np.sqrt(cov_ag.loc["l", "l"]) / ss_ag.l
    sd_y_ag = np.sqrt(cov_ag.loc["y", "y"]) / ss_ag.y
    sd_w_ag = np.sqrt(cov_ag.loc["w", "w"]) / ss_ag.w
    corr_lw_ag = cov_ag.loc["l", "w"] / (np.sqrt(cov_ag.loc["l", "l"] * cov_ag.loc["w", "w"]))
    filas["SOE tendencia AG emergente (niveles)"] = dict(
        H_Y=sd_l_ag / sd_y_ag,
        corr_H_prod=corr_lw_ag,
        C_Y=ag_niv["sigma_c_sobre_y"],
        corr_TBY_Y=ag_niv["corr_tby_y"],
    )

    # Referentes empíricos
    us = momentos_datos().set_index("filtro").loc["HP(1600)"]
    filas["Datos: EUA 1948T1-2019T4 (HP 1600)"] = dict(
        H_Y=us.H_y, corr_H_prod=us.corr_H_prod, C_Y=us.c_y, corr_TBY_Y=np.nan
    )
    panel = momentos_paises()
    em_med = panel[panel.em].median(numeric_only=True)
    mex = panel[panel.code == "MEX"].iloc[0]
    filas["Datos: Mediana 18 emergentes (1995-2019)"] = dict(
        H_Y=np.nan, corr_H_prod=np.nan, C_Y=em_med.sc_sy, corr_TBY_Y=em_med.rho
    )
    filas["Datos: México 1995-2019 (HP 1600)"] = dict(
        H_Y=np.nan, corr_H_prod=np.nan, C_Y=mex.sc_sy, corr_TBY_Y=mex.rho
    )

    return pd.DataFrame.from_dict(filas, orient="index")


if __name__ == "__main__":
    print(construir_tabla().round(3).to_string())
