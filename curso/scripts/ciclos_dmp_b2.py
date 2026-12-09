"""Mazo B2: Dinámica de Merz–Andolfatto, puzzle de Shimer y flujos ENOE 4x4.

Calcula y verifica contra las salidas del curso:
1. IRFs y momentos HP(1600) de ``modelos/merz_andolfatto.mod`` frente al RBC canónico
   (``modelos/rbc_canonico.mod``), documentando ``urate`` vs. ``u_head``.
2. Elasticidad estacionaria d log(theta) / d log(A) comparando Shimer (2005)
   frente a Hagedorn–Manovskii (2008) por diferencia exacta en el excedente A - b.
3. Matriz de transición media 4x4 (F/I/U/N), tasas de entrada/salida y volatilidades
   cíclicas desestacionalizadas HP(1600) de México (2009T1–2024T4) vs. EE.UU.

Uso:
    python3 -m scripts.ciclos_dmp_b2
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from puremacro.data import hp_filter
from puremacro.dsge import load_mod

RAIZ = Path(__file__).resolve().parent.parent
DATA = RAIZ / "data_curso"
SALIDA_DEF = DATA / "b2_labor_dmp_enoe.json"

# Eficiencia mensual del emparejamiento. Con theta(1)=1, p(1)=q(1)=A_M=.45: la tasa
# mensual de hallazgo de Shimer (2005) que acompaña a s=.034 (u*=7.0%), la misma
# p=.45 del DMP dinámico (sistemas_lineales_b2.dmp). Con phi=.5, p y q son
# probabilidades (<=1) mientras A_M**2 <= theta <= 1/A_M**2; main() lo comprueba.
A_M = 0.45


def _solucion_dmp_estacionaria(
    gamma: float,
    b: float,
    beta: float = 0.99 ** (1.0 / 3.0),
    s: float = 0.034,
    phi: float = 0.5,
    A_m: float = A_M,
    a_grid: list[float] | None = None,
) -> dict:
    """Calibra kappa para theta_ss=1 en A=1 y calcula respuesta en A=1.02 y malla."""

    def residuo_ee(kappa: float, A_val: float, th: float) -> float:
        q = A_m * (th ** (-phi))
        return (1.0 - gamma) * (A_val - b) - kappa * (
            (1.0 - beta * (1.0 - s)) / q + gamma * th
        )

    kappa = (1.0 - gamma) * (1.0 - b) / ((1.0 - beta * (1.0 - s)) / A_m + gamma)
    th_1 = brentq(lambda th: residuo_ee(kappa, 1.02, th), 1e-6, 100.0)
    elast = float(np.log(th_1) / np.log(1.02))
    out = {
        "gamma": gamma,
        "b": b,
        "excedente": round(1.0 - b, 4),
        "kappa": round(float(kappa), 4),
        "elasticidad_theta_A": round(elast, 2),
    }
    if a_grid is not None:
        out["theta_grid"] = [
            round(float(brentq(lambda th: residuo_ee(kappa, av, th), 1e-6, 200.0)), 4)
            for av in a_grid
        ]
    return out


def _shimer_mecanismos_avanzados(
    a_grid: list[float],
    beta: float = 0.99 ** (1.0 / 3.0),
    s: float = 0.034,
    phi: float = 0.5,
    A_m: float = A_M,
) -> dict:
    """Calcula salario rígido Hall (2005), Hall-Milgrom (2008) y curva de excedente."""
    r = 1.0 / beta - 1.0

    # Hall (2005): salario fijo w_bar = 0.95
    w_bar = 0.95
    kappa_hall = A_m * (1.0 - w_bar) / (1.0 - beta * (1.0 - s))
    th_hall = [
        round(float((A_m * (av - w_bar) / (kappa_hall * (1.0 - beta * (1.0 - s)))) ** (1.0 / phi)), 4)
        for av in a_grid
    ]
    th_h_102 = (A_m * (1.02 - w_bar) / (kappa_hall * (1.0 - beta * (1.0 - s)))) ** (1.0 / phi)
    hall_rigido = {
        "w_bar": w_bar,
        "kappa": round(float(kappa_hall), 4),
        "elasticidad_theta_A": round(float(np.log(th_h_102) / np.log(1.02)), 2),
        "theta_grid": th_hall,
    }

    # Hall & Milgrom (2008) en b=0.71 frente a Nash simétrico (gamma=0.50, b=0.71)
    nash_b71 = _solucion_dmp_estacionaria(gamma=0.50, b=0.71, beta=beta, s=s, phi=phi, A_m=A_m, a_grid=a_grid)

    b_hm, gamma_hm, delta_bk = 0.71, 0.20, 0.12

    def eq_hm(A_val: float, kappa: float, th: float) -> float:
        q = A_m * (th ** (-phi))
        f = A_m * (th ** (1.0 - phi))
        J_val = kappa / q
        w = A_val - (r + s) * J_val
        WU = (w - b_hm) / (r + s + f)
        rU = b_hm + f * WU
        return (WU - J_val) - (gamma_hm + b_hm - rU) / (r + delta_bk)

    kap_hm = brentq(lambda k: eq_hm(1.0, k, 1.0), 1e-5, 5.0)
    th_hm_102 = brentq(lambda th: eq_hm(1.02, kap_hm, th), 1e-2, 50.0)
    th_hm_grid = [
        round(float(brentq(lambda th: eq_hm(av, kap_hm, th), 1e-2, 100.0)), 4)
        for av in a_grid
    ]
    w_hm_0 = 1.0 - (r + s) * kap_hm
    alpha_r = (r + s) / (r + delta_bk)
    hall_milgrom = {
        "b": b_hm,
        "gamma_hm": gamma_hm,
        "delta_bk": delta_bk,
        "alpha_r": round(float(alpha_r), 3),
        "w_ss": round(float(w_hm_0), 4),
        "kappa": round(float(kap_hm), 4),
        "elasticidad_theta_A": round(float(np.log(th_hm_102) / np.log(1.02)), 2),
        "theta_grid": th_hm_grid,
    }

    b_malla = [round(float(x), 3) for x in np.linspace(0.40, 0.955, 29)]
    elast_nash_g50 = [
        _solucion_dmp_estacionaria(gamma=0.50, b=bv, beta=beta, s=s, phi=phi, A_m=A_m)["elasticidad_theta_A"]
        for bv in b_malla
    ]
    elast_nash_g72 = [
        _solucion_dmp_estacionaria(gamma=0.72, b=bv, beta=beta, s=s, phi=phi, A_m=A_m)["elasticidad_theta_A"]
        for bv in b_malla
    ]

    return {
        "a_grid": a_grid,
        "hall_rigido": hall_rigido,
        "nash_b71": nash_b71,
        "hall_milgrom": hall_milgrom,
        "curva_excedente": {
            "b_grid": b_malla,
            "elast_gamma_050": elast_nash_g50,
            "elast_gamma_072": elast_nash_g72,
        },
    }


def _cps_fujita_ramey() -> dict:
    """Descomposición ins vs. outs sobre cps_transiciones_mensuales.csv (n=435)."""
    cps = pd.read_csv(DATA / "cps_transiciones_mensuales.csv", parse_dates=["date"]).dropna().sort_values("date")
    sub_pre = cps[(cps["date"] >= "1990-02-01") & (cps["date"] < "2020-01-01")].copy()

    def _decomp(df: pd.DataFrame) -> dict:
        sq = df.set_index("date").resample("QS").mean().dropna()
        fq = -np.log(1.0 - sq["p_UE"].clip(0, 0.999))
        sq_r = -np.log(1.0 - sq["p_EU"].clip(0, 0.999))
        u_bar = float((sq_r / (sq_r + fq)).mean())
        res = {"n_trim": int(len(sq)), "p_UE_medio": round(float(sq["p_UE"].mean()), 4), "p_EU_medio": round(float(sq["p_EU"].mean()), 4)}
        for lam in (1600.0, 100000.0):
            lf, _ = hp_filter(np.log(fq), lam)
            ls, _ = hp_filter(np.log(sq_r), lam)
            du_f = (1.0 - u_bar) * (-lf)
            du_s = (1.0 - u_bar) * ls
            du = du_f + du_s
            tag = "hp1600" if lam < 2000 else "shimer1e5"
            res[tag] = {
                "cuota_hallazgo": round(float(np.cov(du, du_f, ddof=0)[0, 1] / np.var(du)), 3),
                "cuota_separacion": round(float(np.cov(du, du_s, ddof=0)[0, 1] / np.var(du)), 3),
            }
        return res

    idx_max_s = cps["p_EU"].idxmax()
    return {
        "rango": f"{cps['date'].min():%Y-%m} a {cps['date'].max():%Y-%m}",
        "n_meses": int(len(cps)),
        "pico_pEU": round(float(cps.loc[idx_max_s, "p_EU"]), 3),
        "fecha_pico_pEU": cps.loc[idx_max_s, "date"].strftime("%Y-%m"),
        "pre_covid": _decomp(sub_pre),
        "completa": _decomp(cps),
    }


def _beveridge_equilibrio(
    beta: float = 0.99 ** (1.0 / 3.0),
    s: float = 0.034,
    phi: float = 0.5,
    A_m: float = A_M,
) -> dict:
    """Lugar geométrico teórico (u,v) en DMP y comparación internacional beveridge_uv.csv."""
    gamma, b = 0.50, 0.71
    am_baja = 0.8 * A_m  # caída de 20% en la eficiencia del emparejamiento
    kap = (1.0 - gamma) * (1.0 - b) / ((1.0 - beta * (1.0 - s)) / A_m + gamma)

    def _theta_eq(A_val: float, A_m: float) -> float:
        return float(brentq(
            lambda th: (1.0 - gamma) * (A_val - b) - kap * ((1.0 - beta * (1.0 - s)) / (A_m * (th ** (-phi))) + gamma * th),
            1e-4, 50.0,
        ))

    def _u_bev(th: float, A_m: float) -> float:
        return s / (s + A_m * (th ** (1.0 - phi)))

    th_base = _theta_eq(1.00, A_m)
    th_recesion = _theta_eq(0.92, A_m)
    th_desajuste = _theta_eq(1.00, am_baja)

    # Sobre la curva p = s(1-u)/u: p <= 1 exige u >= s/(1+s) = 3.3% y, con phi=.5,
    # q = A_m^2/p <= 1 exige u <= s/(s+A_m^2) = 14.4%. La malla queda dentro.
    u_grid = np.linspace(0.045, 0.13, 86)

    def _v_curva(u_arr: np.ndarray, A_m: float) -> list[float]:
        # De s(1-u) = A_m * theta^(1-phi) * u  =>  theta = [s(1-u)/(A_m u)]^(1/(1-phi)), v = theta * u
        vals = u_arr * (s * (1.0 - u_arr) / (A_m * u_arr)) ** (1.0 / (1.0 - phi))
        return [round(float(100.0 * x), 3) for x in vals]

    eq_pts = {}
    for nombre, th_v, am_v in [("base", th_base, A_m), ("recesion_A", th_recesion, A_m), ("eficiencia_Am", th_desajuste, am_baja)]:
        uv = _u_bev(th_v, am_v)
        vv = th_v * uv
        eq_pts[nombre] = {"A_m": round(am_v, 4), "theta": round(th_v, 3),
                          "p": round(am_v * th_v ** (1.0 - phi), 4), "q": round(am_v * th_v ** (-phi), 4),
                          "u_pct": round(100.0 * uv, 2), "v_pct": round(100.0 * vv, 2)}

    bev = pd.read_csv(DATA / "beveridge_uv.csv", parse_dates=["date"])
    paises_uv = {}
    for cc in ("USA", "DEU", "FRA", "ESP"):
        sub = bev[bev["code"] == cc].sort_values("date")
        pre = sub[sub["date"] < "2020-01-01"]
        post = sub[sub["date"] >= "2020-01-01"]
        paises_uv[cc] = {
            "pre_u": [round(float(x), 2) for x in pre["urate"]],
            "pre_v": [round(float(x), 2) for x in pre["vrate"]],
            "post_u": [round(float(x), 2) for x in post["urate"]],
            "post_v": [round(float(x), 2) for x in post["vrate"]],
        }

    return {
        "A_m_base": A_m,
        "A_m_baja": round(am_baja, 4),
        "kappa": round(kap, 4),
        "u_grid_pct": [round(float(100.0 * u), 2) for u in u_grid],
        "v_curva_Am_base_pct": _v_curva(u_grid, A_m),
        "v_curva_Am_baja_pct": _v_curva(u_grid, am_baja),
        "equilibrios": eq_pts,
        "paises_uv": paises_uv,
    }


def _irfs_ma_vs_rbc(horizonte: int = 21) -> dict:
    """Resuelve Merz–Andolfatto y RBC canónico a primer orden (HP 1600)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "divide by zero", RuntimeWarning)
        warnings.filterwarnings("ignore", "forecast-error variance is zero")
        ma = load_mod(str(RAIZ / "modelos" / "merz_andolfatto.mod"))
        res_ma = ma.stoch_simul(order=1, irf=horizonte, hp_filter=1600)
        rbc = load_mod(str(RAIZ / "modelos" / "rbc_canonico.mod"))
        res_rbc = rbc.stoch_simul(order=1, irf=horizonte, hp_filter=1600)

    mom = res_ma.theoretical_moments.moments
    C = res_ma.theoretical_moments.correlation
    ratio = float(mom.loc["lth", "Std.Dev."] / mom.loc["lpr", "Std.Dev."])

    irf_ma = res_ma.irfs
    irf_rbc = res_rbc.irfs
    ss_ma = res_ma.dr.ys
    ss_rbc = res_rbc.dr.ys

    def pct(s, v_ss):
        return (100.0 * s.to_numpy() / float(v_ss)).tolist()

    return {
        "momentos": {
            "ratio_shimer_ma": round(ratio, 3),
            "corr_urate_y": round(float(C.loc["urate", "y"]), 3),
            "corr_urate_v": round(float(C.loc["urate", "v"]), 3),
            "corr_uhead_y": round(float(C.loc["u_head", "y"]), 3),
            "corr_uhead_theta": round(float(C.loc["u_head", "theta"]), 3),
            "corr_uhead_v": round(float(C.loc["u_head", "v"]), 3),
        },
        "t": list(range(horizonte)),
        "MA": {
            "y": pct(irf_ma["y_e_a"], ss_ma["y"]),
            "n": pct(irf_ma["n_e_a"], ss_ma["n"]),
            "v": pct(irf_ma["v_e_a"], ss_ma["v"]),
            "theta": pct(irf_ma["theta_e_a"], ss_ma["theta"]),
            "prod": pct(irf_ma["prod_e_a"], ss_ma["prod"]),
        },
        "RBC": {
            "y": pct(irf_rbc["y_e_a"], ss_rbc["y"]),
            "l": pct(irf_rbc["l_e_a"], ss_rbc["l"]),
            "prod": (
                100.0
                * (
                    irf_rbc["y_e_a"].to_numpy() / float(ss_rbc["y"])
                    - irf_rbc["l_e_a"].to_numpy() / float(ss_rbc["l"])
                )
            ).tolist(),
        },
    }


def _enoe_mex() -> dict:
    """Reproduce la matriz 4x4 media y volatilidades cíclicas de ENOE vs. EE.UU."""
    tp = pd.read_parquet(DATA / "enoe_transitions_quarterly_observed.parquet").sort_index()
    comp = ~(tp[["p_IU", "p_UI", "p_NU"]] == 0).all(axis=1)
    tp_val = tp.loc[comp]
    P_mean = tp_val.mean()

    st = pd.read_parquet(DATA / "enoe_stocks_monthly.parquet").sort_index()
    pet = st[["F", "I", "U", "N"]].sum(axis=1)
    u_mx_m = 100.0 * st["U"] / (st["F"] + st["I"] + st["U"])
    inf_m = 100.0 * st["I"] / (st["F"] + st["I"])
    inac_m = 100.0 * st["N"] / pet

    # Promedios trimestrales sobre 2009T1–2024T4 con interpolación lineal del hueco 2020T2
    df_m = pd.DataFrame({"u_mx": u_mx_m, "inf": inf_m, "inac": inac_m})
    df_q = df_m.resample("QE").mean().loc["2009-01-01":"2024-12-31"]
    df_q = df_q.interpolate(method="linear")
    # Desestacionalización por dummy de trimestre (misma convención de T08_A celda 11)
    vols_mx = {}
    for col in ("u_mx", "inf", "inac"):
        s_des = df_q[col] - df_q.groupby(df_q.index.quarter)[col].transform("mean")
        ciclo, _ = hp_filter(s_des, 1600.0)
        vols_mx[col] = round(float(ciclo.std(ddof=1)), 2)

    ur = pd.read_csv(DATA / "UNRATE.csv", parse_dates=["observation_date"]).set_index("observation_date")["UNRATE"]
    ur_q = ur.resample("QE").mean().loc["2009-01-01":"2024-12-31"]
    ciclo_us, _ = hp_filter(ur_q, 1600.0)
    vol_us = round(float(ciclo_us.std(ddof=1)), 2)

    return {
        "n_meses_matriz": int(len(tp_val)),
        "P_media": {k: round(float(v), 4) for k, v in P_mean.items()},
        "tasas_derivadas": {
            "f_U": round(float(P_mean["p_UF"] + P_mean["p_UI"]), 4),
            "f_N": round(float(P_mean["p_NF"] + P_mean["p_NI"]), 4),
            "s_F": round(float(P_mean["p_FU"] + P_mean["p_FN"]), 4),
            "s_I": round(float(P_mean["p_IU"] + P_mean["p_IN"]), 4),
            "p_FI": round(float(P_mean["p_FI"]), 4),
            "p_IF": round(float(P_mean["p_IF"]), 4),
            "p_UI": round(float(P_mean["p_UI"]), 4),
            "p_UF": round(float(P_mean["p_UF"]), 4),
        },
        "niveles_medios_pct": {
            "u_mx": round(float(u_mx_m.mean()), 2),
            "inf_sobre_emp": round(float(inf_m.mean()), 2),
            "u_sobre_pet": round(float((100.0 * st["U"] / pet).mean()), 2),
            "I_sobre_pet": round(float((100.0 * st["I"] / pet).mean()), 2),
            "N_sobre_pet": round(float(inac_m.mean()), 2),
        },
        "volatilidad_ciclo_pp": {
            "EUA_u": vol_us,
            "MEX_u": vols_mx["u_mx"],
            "MEX_inf": vols_mx["inf"],
            "MEX_inac": vols_mx["inac"],
        },
    }


def _comprobar_probabilidades(dmp: dict, bev: dict, phi: float = 0.5) -> dict:
    """p = A_m theta^(1-phi) y q = A_m theta^(-phi) deben ser <= 1 en todo punto mostrado."""
    am = dmp["A_m"]
    thetas = [1.0]
    for clave in ("shimer", "hagedorn_manovskii", "nash_b71", "hall_rigido", "hall_milgrom"):
        thetas += dmp[clave]["theta_grid"] + [1.02 ** dmp[clave]["elasticidad_theta_A"]]
    ce = dmp["curva_excedente"]
    thetas += [1.02 ** e for e in ce["elast_gamma_050"] + ce["elast_gamma_072"]]
    pares = [(am, th) for th in thetas]
    u = np.array(bev["u_grid_pct"])
    for clave, am_c in (("v_curva_Am_base_pct", bev["A_m_base"]), ("v_curva_Am_baja_pct", bev["A_m_baja"])):
        pares += [(am_c, th) for th in np.array(bev[clave]) / u]
    pares += [(e["A_m"], e["theta"]) for e in bev["equilibrios"].values()]
    a, th = np.array(pares).T
    cotas = {"p_max": round(float(np.max(a * th ** (1.0 - phi))), 4),
             "q_max": round(float(np.max(a * th ** (-phi))), 4)}
    if max(cotas.values()) > 1.0:
        raise ValueError(f"p o q mayor que 1 en un punto mostrado: {cotas}")
    return cotas


def main(salida: Path = SALIDA_DEF) -> dict:
    # Malla de A a +/-2.5%: con A_M=.45, el salario rígido y Hagedorn-Manovskii
    # llevarían q por encima de 1 bajo A=.9725.
    a_grid = [round(float(x), 4) for x in np.linspace(0.975, 1.025, 21)]
    dmp_shimer = _solucion_dmp_estacionaria(gamma=0.72, b=0.40, a_grid=a_grid)
    dmp_hm = _solucion_dmp_estacionaria(gamma=0.052, b=0.955, a_grid=a_grid)
    mec_shimer = _shimer_mecanismos_avanzados(a_grid)
    cps_decomp = _cps_fujita_ramey()
    bev_eq = _beveridge_equilibrio()
    ma_rbc = _irfs_ma_vs_rbc(21)
    enoe = _enoe_mex()

    dmp_comp = {
        "A_m": A_M,
        "shimer": dmp_shimer,
        "hagedorn_manovskii": dmp_hm,
        **mec_shimer,
    }
    dmp_comp["cotas_pq"] = _comprobar_probabilidades(dmp_comp, bev_eq)
    out = {
        "dmp_comparativa": dmp_comp,
        "cps_fujita_ramey": cps_decomp,
        "beveridge_equilibrio": bev_eq,
        "merz_andolfatto": ma_rbc,
        "enoe_mexico": enoe,
    }
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(
        f"DMP elast theta/A: Shimer={dmp_shimer['elasticidad_theta_A']} vs "
        f"Nash(b=.71)={mec_shimer['nash_b71']['elasticidad_theta_A']} vs "
        f"HM={dmp_hm['elasticidad_theta_A']} vs "
        f"Hall_rigido={mec_shimer['hall_rigido']['elasticidad_theta_A']} vs "
        f"Hall-Milgrom={mec_shimer['hall_milgrom']['elasticidad_theta_A']}"
    )
    print(f"CPS pre-COVID HP1600={cps_decomp['pre_covid']['hp1600']} | completa HP1600={cps_decomp['completa']['hp1600']}")
    print(f"Beveridge equilibrios: {bev_eq['equilibrios']}")
    print(f"A_m={A_M}: p, q <= 1 en todos los puntos mostrados {dmp_comp['cotas_pq']}")
    print(f"Merz-Andolfatto momentos: {ma_rbc['momentos']}")
    print(f"ENOE tasas={enoe['tasas_derivadas']}  vols={enoe['volatilidad_ciclo_pp']}")
    return out


if __name__ == "__main__":
    main()
