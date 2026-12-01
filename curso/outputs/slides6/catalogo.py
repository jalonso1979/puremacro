"""Exporta los jacobianos y las reglas de primer orden en las unidades de cada .mod."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from puremacro.dsge import load_mod
from scripts.ciclos_rbc_a4 import anclas_monetarias, peso_dinero

OUT = Path(__file__).resolve().parent
MODELOS = OUT.parents[1] / "modelos"

# Con ocio logarítmico, mu fija las horas estacionarias en 1/3 en el ejemplo de Bellman.
renta_capital = 1 / 0.99 - 1 + 0.025
consumo_producto = 1 - 0.025 * 0.33 / renta_capital
mu_bellman = 2 * (1 - 0.33) / consumo_producto
# Se muestran también las calibraciones de uso del capital con los parámetros
# redondeados publicados en la lámina de 1995T1–2019T4.
capital_muestra = {"psi_u": 0.404040404, "phi_k": 4.01, "rho_i": 0.985}
dinero = anclas_monetarias()
CASOS = {
    "RBC canónico": ("rbc_canonico", {}),
    "RBC del ejemplo de Bellman": ("rbc_canonico", {"nu": 1.0, "mu": mu_bellman}),
    "Dos tecnologías": ("a4_estimacion_tecnologias", {}),
    "Capital intangible": ("a4_capital_intangible", {}),
    "MIU separable": (
        "a4_rbc_miu",
        {
            **dinero,
            "sigma": 2.0,
            "eta_m": -1.0,
            "rho_m": 0.8,
            "omega_c": peso_dinero(-1.0, dinero),
        },
    ),
    "MIU complementos": (
        "a4_rbc_miu",
        {
            **dinero,
            "sigma": 1.5,
            "eta_m": -2.0,
            "rho_m": 0.8,
            "omega_c": peso_dinero(-2.0, dinero),
        },
    ),
    "CIA consumo": ("a4_rbc_cia", {**dinero, "cash_i": 0}),
    "CIA consumo e inversión": ("a4_rbc_cia", {**dinero, "cash_i": 1}),
    "Cho-Cooley": ("b1_cho_cooley", {}),
    "Cho-Cooley con semana del capital": ("b1_cho_cooley", {"psi": 0.33}),
    "Labor hoarding": ("b1_labor_hoarding", {"sigma_s": 1.5}),
    "Hogar y mercado": ("b1_home_prod_ces", {}),
    "Utilización": ("b1_var_util", {}),
    "Capital instalado": ("b1_cap_adj", {}),
    "Capital instalado con utilización estimada": (
        "b1_cap_adj",
        {**capital_muestra, "uso_variable": 1},
    ),
    "Capital instalado con utilización fija": (
        "b1_cap_adj",
        {**capital_muestra, "uso_variable": 0},
    ),
    "Ajuste en inversión": ("b1_inv_adj", {"phi_i": 2.5}),
    "Economía abierta": ("b1_soe_sgu", {}),
    "Economía abierta y fisco": ("b1_soe_gov", {}),
    "Capital de trabajo": ("b1_soe_wkcap", {}),
    "Economía abierta completa": ("b1_soe_completo", {}),
    "Tendencia estocástica": ("b1_soe_ag", {}),
}


def catalogo():
    entradas, indice = [], []
    for caso, (archivo, parametros) in CASOS.items():
        modelo = load_mod(MODELOS / (archivo + ".mod"), params=parametros)
        assert modelo.is_determinate, caso
        variables, choques = list(modelo.variables), list(modelo.shocks)
        reglas = modelo.decision_rules()
        # Las columnas de ghx sólo enumeran los estados; recuperar el orden completo.
        P = reglas.ghx.reindex(
            index=variables, columns=variables, fill_value=0
        ).to_numpy()
        Q = reglas.ghu.loc[variables, choques].to_numpy()
        adelanto, actual, rezago, innovacion = (
            modelo.A_plus,
            modelo.A_0,
            modelo.A_minus,
            modelo.B_u,
        )
        ecuaciones = range(1, len(variables) + 1)
        matrices = {
            "J+": (adelanto, ecuaciones, variables),
            "J0": (actual, ecuaciones, variables),
            "J-": (rezago, ecuaciones, variables),
            "Je": (innovacion, ecuaciones, choques),
            "P*": (P, variables, variables),
            "Q*": (Q, variables, choques),
        }
        for clave, (matriz, filas, columnas) in matrices.items():
            for i, j in zip(*np.nonzero(matriz)):
                entradas.append(
                    [caso, archivo, clave, filas[i], columnas[j], matriz[i, j]]
                )
        rx = np.abs(adelanto @ P @ P + actual @ P + rezago).max()
        re = np.abs((adelanto @ P + actual) @ Q + innovacion).max()
        assert max(rx, re) < 1e-8, (caso, rx, re)
        indice.append(
            [
                caso,
                archivo,
                len(variables),
                len(modelo.states),
                len(choques),
                rx,
                re,
                ",".join(variables),
                ",".join(modelo.states),
                ",".join(choques),
                json.dumps(parametros, sort_keys=True),
            ]
        )
        print(caso, len(variables), f"residuo máximo {max(rx, re):.2g}", flush=True)
    pd.DataFrame(
        entradas,
        columns=[
            "sistema",
            "archivo",
            "matriz",
            "fila",
            "columna",
            "coeficiente",
        ],
    ).to_csv(OUT / "coeficientes_completos.csv", index=False, float_format="%.16g")
    pd.DataFrame(
        indice,
        columns=[
            "sistema",
            "archivo",
            "variables",
            "estados",
            "choques",
            "residuo_estado",
            "residuo_innovacion",
            "orden_variables",
            "orden_estados",
            "orden_innovaciones",
            "parametros_que_cambian_el_mod",
        ],
    ).to_csv(OUT / "indice_sistemas.csv", index=False, float_format="%.7g")


if __name__ == "__main__":
    catalogo()
