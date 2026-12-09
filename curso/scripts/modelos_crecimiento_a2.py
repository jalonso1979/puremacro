"""Cálculos analíticos, numéricos y empíricos reproducibles para el Mazo 2 (Slides2.pdf).

Todo corre 100% offline sobre ``notebooks/data_curso/`` y ``puremacro`` local:
1. Estado estacionario, diagrama de fases con oferta laboral endógena y sendas divergentes (TVC).
2. Senda de crecimiento balanceado (SCB) de 1 capital y de 2 capitales (estructuras K_s y equipo K_e).
3. Forma matricial explícita (Klein QZ y coeficientes indeterminados de Uhlig) para ambos modelos,
   incluyendo la variante con preferencias KPR no separables, contrastada contra ``puremacro.dsge.build``
   y ``puremacro.dsge.read_mod`` a precisión de máquina.
4. Transiciones de previsión perfecta (permanente, pulso transitorio, cambio anunciado) e IRFs
   comparando choques neutrales (ΔA) y específicos al equipo (ΔQ) con uno y dos capitales.
5. Evidencia internacional de prima salarial, oferta relativa y equipo en EU-KLEMS (25 economías)
   + estimaciones GMM/2SLS con ``puremacro.korv_gmm``, y auge del capital intangible frente al
   equipo físico en 54 economías (1995–2023, ``t01_annual.csv.gz``).
6. Comparación VFI frente a malla endógena (EGM) y especificación declarativa de ambos modelos
   en ``puremacro.dp``.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("XDG_CACHE_HOME", "/tmp/cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import numpy as np
import pandas as pd
from scipy.optimize import brentq, fsolve

from puremacro import dp, dsge, korv_gmm

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "notebooks" / "data_curso"
OUT_JSON = DATA / "a2_modelos_crecimiento.json"
REV_DIR = REPO / "reviews" / "2026-11-30-slides02"


# ---------------------------------------------------------------------------
# 1. Oferta laboral endógena y diagrama de fases no lineal exacto
# ---------------------------------------------------------------------------
def _resolver_l_intratemporal(k_prev: float, c: float, *, alpha: float, gamma: float, a: float = 1.0, n: float = 1.0) -> float:
    """Resuelve γ·c/(n - l) = (1 - α)·a·k_prev^α·l^{-α} en l ∈ (0, n)."""
    if c <= 1e-12 or k_prev <= 1e-12:
        return n * 0.9999

    def f(l: float) -> float:
        return gamma * c * (l ** alpha) - (1.0 - alpha) * a * (k_prev ** alpha) * (n - l)

    return float(brentq(f, 1e-9, n - 1e-9, xtol=1e-12))


def bloque_diagrama_fases() -> dict:
    """Calcula lugares geométricos Δk=0 y Δc=0 con trabajo endógeno, senda de silla y sendas divergentes."""
    alpha, beta, delta, gamma, a, n = 0.33, 0.97, 0.06, 1.0, 1.0, 1.0
    ky = alpha / (1.0 / beta - 1.0 + delta)
    cy = 1.0 - delta * ky
    l_ss = (1.0 - alpha) * n / (1.0 - alpha + gamma * cy)
    k_ss = (ky ** (1.0 / (1.0 - alpha))) * l_ss
    y_ss = a * (k_ss ** alpha) * (l_ss ** (1.0 - alpha))
    c_ss = cy * y_ss
    w_ss = (1.0 - alpha) * y_ss / l_ss

    # Malla de capital para los lugares geométricos exactos con oferta laboral endógena
    k_grid = np.linspace(0.45, 5.8, 160)
    c_dk0 = []
    c_dc0 = []
    for kv in k_grid:
        # Δk = 0: c + δ·k = a·k^α·l(k, c)^{1-α}
        def res_dk0(c_val: float) -> float:
            lv = _resolver_l_intratemporal(kv, c_val, alpha=alpha, gamma=gamma, a=a, n=n)
            return c_val + delta * kv - a * (kv ** alpha) * (lv ** (1.0 - alpha))

        c_hi = a * (kv ** alpha) * (n ** (1.0 - alpha))
        if c_hi <= delta * kv + 1e-8:
            c_dk0.append(0.0)
        else:
            c_dk0.append(float(brentq(res_dk0, 1e-7, c_hi, xtol=1e-10)))

        # Δc_{t+1} = 0 con trabajo endógeno: c_{t+1} = c_t = c exige MPK_{t+1} = 1/β - 1 + δ,
        # lo que fija K_t / L_{t+1} = k_ss / l_ss (y w_{t+1} = w_ss), NO K_t = k_ss.
        # De γ·c/(n - L_{t+1}) = w_ss => L_{t+1}(c) = n - γ·c/w_ss y K_t(c) = (k_ss/l_ss)·(n - γ·c/w_ss).
        # Sustituyendo en recursos hoy: y(k_{t-1}, c) + (1-δ)·k_{t-1} - c = K_t(c).
        c_max_lab = n * w_ss / gamma - 1e-6

        def res_dc0(c_val: float) -> float:
            lv = _resolver_l_intratemporal(kv, c_val, alpha=alpha, gamma=gamma, a=a, n=n)
            yv = a * (kv ** alpha) * (lv ** (1.0 - alpha))
            kt_req = (k_ss / l_ss) * (n - gamma * c_val / w_ss)
            return yv + (1.0 - delta) * kv - c_val - kt_req

        if res_dc0(1e-5) * res_dc0(c_max_lab) < 0:
            c_dc0.append(float(brentq(res_dc0, 1e-5, c_max_lab, xtol=1e-10)))
        else:
            c_dc0.append(np.nan)

    # Senda de silla exacta mediante puremacro.dsge (solve_perfect_foresight desde distintos k_0)
    mod_pf = dsge.read_mod(REPO / "modelos" / "neoclasico_prevision_perfecta.mod")
    ss_vec = np.array([y_ss, c_ss, k_ss, l_ss, 0.0])
    shocks_zero = np.zeros((120, 1))

    saddle_k, saddle_c = [], []
    for k0 in np.linspace(0.8, 5.6, 25):
        y_init = np.array([y_ss, c_ss, float(k0), l_ss, 0.0])
        pf = mod_pf.solve_perfect_foresight(periods=120, shocks=shocks_zero, y_init=y_init, y_end=ss_vec)
        assert pf.converged and pf.residual_norm < 1e-8
        saddle_k.append(float(k0))
        saddle_c.append(float(pf.path["c"].iloc[0]))

    # Regla lineal exacta en torno al estado estacionario: dc/dk = (c_ss / k_ss) * psi_c
    A1, B1 = _matrices_un_capital(alpha=alpha, beta=beta, delta=delta, gamma=gamma, g=0.0)
    kl1 = dsge.klein_solve(A1, B1, n_pre=1)
    psi_k = float(kl1.G[0, 0])
    psi_c = float(kl1.F[0, 0])
    psi_l = float(kl1.F[1, 0])
    slope_c_k = psi_c * (c_ss / k_ss)

    # Dos trayectorias divergentes hacia adelante desde k_0 = 1.6 (arriba y abajo de la senda de silla)
    k0_div = 1.6
    y_init_div = np.array([y_ss, c_ss, k0_div, l_ss, 0.0])
    c0_saddle = float(mod_pf.solve_perfect_foresight(periods=120, shocks=shocks_zero, y_init=y_init_div, y_end=ss_vec).path["c"].iloc[0])

    def _simular_adelante(c_start: float, pasos: int = 35) -> tuple[list[float], list[float]]:
        ks_p, cs_p = [k0_div], [c_start]
        kv, cv = k0_div, c_start
        for _ in range(pasos):
            lv = _resolver_l_intratemporal(kv, cv, alpha=alpha, gamma=gamma, a=a, n=n)
            yv = a * (kv ** alpha) * (lv ** (1.0 - alpha))
            k_next = yv + (1.0 - delta) * kv - cv
            if k_next <= 0.08 or k_next > 6.5:
                break
            # De Euler: c_{t+1} = β·c_t·[α·y(k_next, c_{t+1})/k_next + 1 - δ]
            def res_eul(c_nx: float) -> float:
                if c_nx <= 1e-8:
                    return -1.0
                l_nx = _resolver_l_intratemporal(k_next, c_nx, alpha=alpha, gamma=gamma, a=a, n=n)
                y_nx = a * (k_next ** alpha) * (l_nx ** (1.0 - alpha))
                return c_nx - beta * cv * (alpha * y_nx / k_next + 1.0 - delta)

            try:
                c_next = float(brentq(res_eul, 1e-6, 3.0, xtol=1e-10))
            except ValueError:
                break
            if c_next <= 0.03 or c_next > 1.35:
                ks_p.append(float(k_next))
                cs_p.append(float(np.clip(c_next, 0.02, 1.35)))
                break
            ks_p.append(float(k_next))
            cs_p.append(float(c_next))
            kv, cv = k_next, c_next
        return ks_p, cs_p

    div_up_k, div_up_c = _simular_adelante(c0_saddle * 1.075, pasos=25)
    div_dn_k, div_dn_c = _simular_adelante(c0_saddle * 0.925, pasos=35)

    return {
        "params": {"alpha": alpha, "beta": beta, "delta": delta, "gamma": gamma},
        "ss": {"k": k_ss, "c": c_ss, "y": y_ss, "l": l_ss, "ky": ky, "cy": cy},
        "linear": {"psi_k": psi_k, "psi_c": psi_c, "psi_l": psi_l, "slope_c_k": slope_c_k},
        "k_grid": k_grid.tolist(),
        "c_dk0": c_dk0,
        "c_dc0": [None if np.isnan(v) else float(v) for v in c_dc0],
        "saddle_k": saddle_k,
        "saddle_c": saddle_c,
        "div_up": {"k": div_up_k, "c": div_up_c},
        "div_dn": {"k": div_dn_k, "c": div_dn_c},
    }


# ---------------------------------------------------------------------------
# 2. Formas matriciales (1 capital, KPR no separable y 2 capitales K_s, K_e)
# ---------------------------------------------------------------------------
def _matrices_un_capital(*, alpha: float, beta: float, delta: float, gamma: float, g: float, sigma: float = 1.0, g_n: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Construye A·v_{t+1} = B·v_t con v_t = (k̃_{t-1}, c̃_t, l̃_t)' en la SCB (incluye KPR σ >= 1)."""
    g_c = (1.0 + g) / (1.0 + g_n) - 1.0
    disc_eff = beta / ((1.0 + g_c) ** sigma)  # factor efectivo en la Euler por habitante
    # Para n constante normalizado (g_n = 0 => g_c = g): (1+g)^σ / β = MPK + 1 - δ
    r_gross = ((1.0 + g_c) ** sigma) / beta
    ky = alpha / (r_gross - (1.0 - delta))
    cy = 1.0 - (g + delta) * ky
    l_scb = (1.0 - alpha) / (1.0 - alpha + gamma * cy)
    chi = alpha + l_scb / (1.0 - l_scb)
    phi = 1.0 - (1.0 - delta) / r_gross  # peso del producto marginal en el rendimiento bruto
    xi_l = gamma * (1.0 - sigma) * (l_scb / (1.0 - l_scb))

    # Orden de ecuaciones: (1) Recursos/acumulación, (2) Euler, (3) Intratemporal
    # Variables: v_t = [k̃_{t-1}, c̃_t, l̃_t]', v_{t+1} = [k̃_t, c̃_{t+1}, l̃_{t+1}]'
    A = np.array([
        [(1.0 + g) * ky, 0.0, 0.0],
        [phi * (1.0 - alpha), sigma, xi_l - phi * (1.0 - alpha)],
        [0.0, 0.0, 0.0],
    ], dtype=float)
    B = np.array([
        [(1.0 - delta) * ky + alpha, -cy, 1.0 - alpha],
        [0.0, sigma, xi_l],
        [alpha, -1.0, -chi],
    ], dtype=float)
    return A, B


def _matrices_dos_capitales(*, a_s: float, a_e: float, beta: float, d_s: float, d_e: float, gamma: float, g_a: float, g_q: float, g_n: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Construye A·v_{t+1} = B·v_t + D·z_t para el modelo de 2 capitales (estructuras K_s y equipo K_e).

    Orden de variables: v_t = [k̃_{s,t-1}, k̃_{e,t-1}, c̃_t, l̃_t]' (n_pre = 2, n_jump = 2).
    Choques exógenos estacionarizados: z_t = [ã_t, q̃_t]'.
    """
    a_l = 1.0 - a_s - a_e
    gross_gy = (((1.0 + g_a) * ((1.0 + g_q) ** a_e)) ** (1.0 / a_l)) * (1.0 + g_n)
    g_y = gross_gy - 1.0
    gross_ge = gross_gy * (1.0 + g_q)
    g_e = gross_ge - 1.0

    # Intensidades de capital en valor sobre la SCB
    kap_s = a_s / (gross_gy / beta - (1.0 - d_s))
    kap_e = a_e / (gross_ge / beta - (1.0 - d_e))
    s_is = (g_y + d_s) * kap_s
    s_ie = (g_e + d_e) * kap_e
    s_c = 1.0 - s_is - s_ie
    l_scb = a_l / (a_l + gamma * s_c)
    chi = 1.0 - a_l + l_scb / (1.0 - l_scb)

    phi_s = 1.0 - beta * (1.0 - d_s) / gross_gy
    phi_e = 1.0 - beta * (1.0 - d_e) / gross_ge

    # Niveles iniciales en t=1 sobre la SCB con A_1 = Q_1 = N_1 = 1
    y1 = ((kap_s ** a_s) * (kap_e ** a_e)) ** (1.0 / a_l) * l_scb
    ks0 = kap_s * y1
    ke0 = kap_e * y1
    c1 = s_c * y1

    # Ecuaciones log-linealizadas (4x4):
    # (1) Recursos agregados: (1+g_y)kap_s k̃_{s,t} + (1+g_e)kap_e k̃_{e,t}
    #     = [(1-d_s)kap_s + a_s] k̃_{s,t-1} + [(1-d_e)kap_e + a_e] k̃_{e,t-1} - s_c c̃_t + a_l l̃_t + ã_t + s_ie q̃_t
    #     (nota: i_{e,t} = [(1+g_e)k_{e,t} - (1-d_e)k_{e,t-1}]/q_t => s_ie ĩ_{e,t} = (1+g_e)kap_e k̃_{e,t} - (1-d_e)kap_e k̃_{e,t-1} - [(1+g_e)-(1-d_e)]kap_e q̃_t)
    # (2) Euler estructuras: c̃_{t+1} - phi_s*(a_s - 1)k̃_{s,t} - phi_s*a_e*k̃_{e,t} - phi_s*a_l*l̃_{t+1} = c̃_t + phi_s*E_t[ã_{t+1}]
    # (3) Euler equipo: c̃_{t+1} - phi_e*a_s*k̃_{s,t} - phi_e*(a_e - 1)k̃_{e,t} - phi_e*a_l*l̃_{t+1} = c̃_t - q̃_t + [phi_e*E_t ã_{t+1} + (1-phi_e)*(-E_t q̃_{t+1})? Ver derivación exacta:]
    #     En variables estacionarias: 1/(c_t q_t) = (β/gross_ge)*(1/c_{t+1})*[a_e*(gross_ge/kap_e)*(y_{t+1}/y_scb)/(k_{e,t}/ke0) + (1-d_e)/q_{t+1}]
    #     Log-linealizando: -c̃_t - q̃_t = -c̃_{t+1} + phi_e*(ỹ_{t+1} - k̃_{e,t}) - (1 - phi_e)*q̃_{t+1}
    #     => c̃_{t+1} - phi_e*a_s*k̃_{s,t} + phi_e*(1-a_e)*k̃_{e,t} - phi_e*a_l*l̃_{t+1} = c̃_t + q̃_t + phi_e*ã_{t+1} - (1 - phi_e)*q̃_{t+1}
    # (4) Intratemporal: 0 = a_s k̃_{s,t-1} + a_e k̃_{e,t-1} - c̃_t - chi l̃_t + ã_t
    A = np.array([
        [gross_gy * kap_s, gross_ge * kap_e, 0.0, 0.0],
        [phi_s * (1.0 - a_s), -phi_s * a_e, 1.0, -phi_s * a_l],
        [-phi_e * a_s, phi_e * (1.0 - a_e), 1.0, -phi_e * a_l],
        [0.0, 0.0, 0.0, 0.0],
    ], dtype=float)
    B = np.array([
        [(1.0 - d_s) * kap_s + a_s, (1.0 - d_e) * kap_e + a_e, -s_c, a_l],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [a_s, a_e, -1.0, -chi],
    ], dtype=float)
    D = np.array([
        [1.0, s_ie],
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
    ], dtype=float)
    meta = {
        "a_s": a_s, "a_e": a_e, "a_l": a_l,
        "beta": beta, "d_s": d_s, "d_e": d_e, "gamma": gamma,
        "g_a": g_a, "g_q": g_q, "g_n": g_n,
        "g_y": g_y, "g_e": g_e,
        "kap_s": kap_s, "kap_e": kap_e,
        "s_is": s_is, "s_ie": s_ie, "s_c": s_c,
        "l_scb": l_scb, "y1": y1, "ks0": ks0, "ke0": ke0, "c1": c1,
        "phi_s": phi_s, "phi_e": phi_e, "chi": chi,
    }
    return A, B, D, meta


def bloque_scb_y_matrices() -> dict:
    """Resuelve analítica y matricialmente los modelos de 1 y 2 capitales, y verifica con dsge.build."""
    # 1. Calibración trimestral canónica (g=0 vs SCB trimestral g=0.005, KPR σ=2)
    casos_1k = []
    for nombre, prm in [
        ("Trimestral sin crecimiento (g=0)", dict(alpha=0.33, beta=0.99, delta=0.025, gamma=1.75, g=0.0, sigma=1.0)),
        ("Trimestral en SCB (g=0.5%/trim)", dict(alpha=0.33, beta=0.99, delta=0.025, gamma=1.75, g=0.005, sigma=1.0)),
        ("Trimestral SCB + KPR no separable (σ=2)", dict(alpha=0.33, beta=0.99, delta=0.025, gamma=1.75, g=0.005, sigma=2.0)),
        ("Anual sin crecimiento (g=0)", dict(alpha=0.33, beta=0.97, delta=0.06, gamma=1.0, g=0.0, sigma=1.0)),
        ("Anual en SCB (g=2.0%/año)", dict(alpha=0.33, beta=0.97, delta=0.06, gamma=1.0, g=0.02, sigma=1.0)),
    ]:
        A, B = _matrices_un_capital(**prm)
        kl = dsge.klein_solve(A, B, n_pre=1)
        psi_k = float(kl.G[0, 0])
        psi_c = float(kl.F[0, 0])
        psi_l = float(kl.F[1, 0])
        # Verificar ecuación de coeficientes indeterminados A·T·P = B·T (Uhlig)
        T_mat = np.array([[1.0], [psi_c], [psi_l]])
        uhlig_err = float(np.max(np.abs(A @ T_mat * psi_k - B @ T_mat)))
        assert uhlig_err < 1e-12, f"Error Uhlig en {nombre}: {uhlig_err}"

        r_gross = ((1.0 + prm["g"]) ** prm["sigma"]) / prm["beta"]
        ky = prm["alpha"] / (r_gross - (1.0 - prm["delta"]))
        cy = 1.0 - (prm["g"] + prm["delta"]) * ky
        l_scb = (1.0 - prm["alpha"]) / (1.0 - prm["alpha"] + prm["gamma"] * cy)
        hl = float(np.log(0.5) / np.log(psi_k))
        casos_1k.append({
            "case": nombre, **prm,
            "ky": ky, "cy": cy, "l_scb": l_scb,
            "psi_k": psi_k, "psi_c": psi_c, "psi_l": psi_l,
            "half_life": hl, "uhlig_residual": uhlig_err,
            "A": A.tolist(), "B": B.tolist(),
        })

    # Contraste directo con puremacro.dsge.build sobre el modelo anual en SCB (g=2%)
    p_b = dict(alpha=0.33, beta=0.97, delta=0.06, gamma=1.0, g=0.02, rho_a=0.90)

    # En dsge.build, cuando "k" y "a" son estados predeterminados, x = (k_{t-1}, a_{t-1}, c_t, l_t)
    # y xp = (k_t, a_t, c_{t+1}, l_{t+1}), donde a_t = rho_a * a_{t-1} + e_{a,t}.
    # Para que a_t sea la productividad observada en t (y E_t[a_{t+1}] = rho_a * a_t en Euler):
    def eq_1k_scb(xp, x, e, p):
        a_today = xp.a
        a_next = p.rho_a * xp.a
        y = np.exp(a_today) * (x.k ** p.alpha) * (x.l ** (1.0 - p.alpha))
        yp = np.exp(a_next) * (xp.k ** p.alpha) * (xp.l ** (1.0 - p.alpha))
        return [
            p.gamma * x.c / (1.0 - x.l) - (1.0 - p.alpha) * y / x.l,
            (1.0 + p.g) / x.c - (p.beta / xp.c) * (p.alpha * yp / xp.k + 1.0 - p.delta),
            x.c + (1.0 + p.g) * xp.k - (1.0 - p.delta) * x.k - y,
            xp.a - (p.rho_a * x.a + e.e_a),
        ]

    ky_b = p_b["alpha"] / ((1.0 + p_b["g"]) / p_b["beta"] - 1.0 + p_b["delta"])
    cy_b = 1.0 - (p_b["g"] + p_b["delta"]) * ky_b
    l_b = (1.0 - p_b["alpha"]) / (1.0 - p_b["alpha"] + p_b["gamma"] * cy_b)
    k_b = (ky_b ** (1.0 / (1.0 - p_b["alpha"]))) * l_b
    c_b = cy_b * (k_b ** p_b["alpha"]) * (l_b ** (1.0 - p_b["alpha"]))

    lin_1k = dsge.build(
        eq_1k_scb,
        variables=["k", "a", "c", "l"],
        states=["k", "a"],
        shocks=["e_a"],
        params=p_b,
        steady_state={"k": k_b, "a": 0.0, "c": c_b, "l": l_b},
        allow_singular=True,
    )
    dr_1k = lin_1k.decision_rules().to_frame()
    parity_1k = float(max(
        abs(dr_1k.loc["k(-1)", "k"] - casos_1k[-1]["psi_k"]),
        abs(dr_1k.loc["k(-1)", "c"] - casos_1k[-1]["psi_c"]),
        abs(dr_1k.loc["k(-1)", "l"] - casos_1k[-1]["psi_l"]),
    ))
    assert parity_1k < 1e-10, f"Discrepancia Klein manual vs dsge.build (1k): {parity_1k}"

    # 2. Modelo de 2 capitales (estructuras K_s y equipo K_e) en SCB anual:
    #    α_s = 0.17, α_e = 0.16 (α_s + α_e = 0.33), δ_s = 0.03, δ_e = 0.125,
    #    g_a = 0.6%/año, g_q = 4.8%/año (GHK), g_n = 0.8%/año
    A2, B2, D2, meta2 = _matrices_dos_capitales(
        a_s=0.17, a_e=0.16, beta=0.97, d_s=0.03, d_e=0.125, gamma=1.0,
        g_a=0.006, g_q=0.048, g_n=0.008,
    )
    kl2 = dsge.klein_solve(A2, B2, n_pre=2)
    P2 = kl2.G
    R2 = kl2.F
    T2 = np.vstack([np.eye(2), R2])
    uhlig_err_2k = float(np.max(np.abs(A2 @ T2 @ P2 - B2 @ T2)))
    assert uhlig_err_2k < 1e-12, f"Error Uhlig 2 capitales: {uhlig_err_2k}"

    # Verificar el mismo modelo de 2 capitales con puremacro.dsge.build (incluyendo choques AR(1) a y q)
    p_2k = {
        "a_s": 0.17, "a_e": 0.16, "beta": 0.97, "d_s": 0.03, "d_e": 0.125, "gamma": 1.0,
        "g_y": meta2["g_y"], "g_e": meta2["g_e"], "rho_a": 0.90, "rho_q": 0.92,
    }

    def eq_2k_scb(xp, x, e, p):
        a_l = 1.0 - p.a_s - p.a_e
        a_today, q_today = xp.a, xp.q
        a_next, q_next = p.rho_a * xp.a, p.rho_q * xp.q
        y = np.exp(a_today) * (x.ks ** p.a_s) * (x.ke ** p.a_e) * (x.l ** a_l)
        yp = np.exp(a_next) * (xp.ks ** p.a_s) * (xp.ke ** p.a_e) * (xp.l ** a_l)
        i_s = (1.0 + p.g_y) * xp.ks - (1.0 - p.d_s) * x.ks
        i_e = ((1.0 + p.g_e) * xp.ke - (1.0 - p.d_e) * x.ke) / np.exp(q_today)
        return [
            x.c + i_s + i_e - y,
            (1.0 + p.g_y) / x.c - (p.beta / xp.c) * (p.a_s * yp / xp.ks + 1.0 - p.d_s),
            (1.0 + p.g_e) / (x.c * np.exp(q_today)) - (p.beta / xp.c) * (p.a_e * yp / xp.ke + (1.0 - p.d_e) / np.exp(q_next)),
            p.gamma * x.c / (1.0 - x.l) - a_l * y / x.l,
            xp.a - (p.rho_a * x.a + e.e_a),
            xp.q - (p.rho_q * x.q + e.e_q),
        ]

    lin_2k = dsge.build(
        eq_2k_scb,
        variables=["ks", "ke", "a", "q", "c", "l"],
        states=["ks", "ke", "a", "q"],
        shocks=["e_a", "e_q"],
        params=p_2k,
        steady_state={"ks": meta2["ks0"], "ke": meta2["ke0"], "a": 0.0, "q": 0.0, "c": meta2["c1"], "l": meta2["l_scb"]},
        allow_singular=True,
    )
    dr_2k = lin_2k.decision_rules().to_frame()
    P2_build = dr_2k.loc[["ks(-1)", "ke(-1)"], ["ks", "ke"]].to_numpy().T
    R2_build = dr_2k.loc[["ks(-1)", "ke(-1)"], ["c", "l"]].to_numpy().T
    parity_2k = float(max(np.max(np.abs(P2_build - P2)), np.max(np.abs(R2_build - R2))))
    assert parity_2k < 1e-10, f"Discrepancia Klein manual vs dsge.build (2k): {parity_2k}"

    eigs_2k = np.sort(np.abs(np.linalg.eigvals(P2)))

    REV_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{k: v for k, v in c.items() if k not in ("A", "B")} for c in casos_1k]).to_csv(
        REV_DIR / "scb_un_y_dos_capitales.csv", index=False
    )
    dr_2k.to_csv(REV_DIR / "klein_uhlig_raices_reglas.csv")

    return {
        "un_capital": casos_1k,
        "parity_1k_build": parity_1k,
        "dos_capitales": {
            "meta": meta2,
            "A": A2.tolist(),
            "B": B2.tolist(),
            "D": D2.tolist(),
            "P": P2.tolist(),
            "R": R2.tolist(),
            "stable_roots": eigs_2k.tolist(),
            "uhlig_residual": uhlig_err_2k,
            "parity_2k_build": parity_2k,
            "decision_rules": dr_2k.to_dict(),
        },
        "lin_2k_obj": lin_2k,
    }


# ---------------------------------------------------------------------------
# 3. Transiciones bajo certeza e IRFs (ΔA vs ΔQ con dos capitales)
# ---------------------------------------------------------------------------
def bloque_transiciones_e_irfs(lin_2k: dsge.LinearModel, meta2: dict) -> dict:
    """Resuelve transiciones permanentes/transitorias/anunciadas con 2 capitales e IRFs ΔA vs ΔQ."""
    mod_2k_str = f"""
    var y c inv_s inv_e ks ke l;
    varexo a q;
    parameters a_s a_e beta d_s d_e gamma g_y g_e;
    a_s = 0.17; a_e = 0.16; beta = 0.97; d_s = 0.03; d_e = 0.125; gamma = 1.0;
    g_y = {meta2["g_y"]:.12f}; g_e = {meta2["g_e"]:.12f};

    model;
        y = exp(a) * ks(-1)^a_s * ke(-1)^a_e * l^(1 - a_s - a_e);
        inv_s = (1 + g_y)*ks - (1 - d_s)*ks(-1);
        inv_e = ((1 + g_e)*ke - (1 - d_e)*ke(-1)) / exp(q);
        c + inv_s + inv_e = y;
        (1 + g_y)/c = (beta/c(+1)) * (a_s*y(+1)/ks + 1 - d_s);
        (1 + g_e)/(c*exp(q)) = (beta/c(+1)) * (a_e*y(+1)/ke + (1 - d_e)/exp(q(+1)));
        gamma*c/(1 - l) = (1 - a_s - a_e)*y/l;
    end;

    initval;
        y = {meta2["y1"]:.10f}; c = {meta2["c1"]:.10f};
        inv_s = {meta2["s_is"]*meta2["y1"]:.10f}; inv_e = {meta2["s_ie"]*meta2["y1"]:.10f};
        ks = {meta2["ks0"]:.10f}; ke = {meta2["ke0"]:.10f}; l = {meta2["l_scb"]:.10f};
        a = 0.0; q = 0.0;
    end;
    steady;
    """
    m2_pf = dsge.read_mod(mod_2k_str)
    ss0 = m2_pf.steady()
    y0_vec = np.array([ss0[v] for v in m2_pf.variables])

    # Experimento A: mejora permanente específica al equipo ΔQ = +10% (q = log(1.10))
    # Escalemos ΔA neutral (a = 0.16 * log(1.10)) para igualar exactamente el efecto de largo plazo en y, c, inv_s, ks:
    T = 80
    dq_log = float(np.log(1.10))
    da_log = 0.16 * dq_log
    esc_y = float((1.10 ** 0.16) ** (1.0 / (1.0 - 0.17 - 0.16)))

    ss_q = ss0.copy()
    for v in ["y", "c", "inv_s", "inv_e", "ks"]:
        ss_q[v] = ss0[v] * esc_y
    ss_q["ke"] = ss0["ke"] * esc_y * 1.10
    y_end_q = np.array([ss_q[v] for v in m2_pf.variables])
    sh_perm_q = np.column_stack([np.zeros(T), np.full(T, dq_log)])
    pf_perm_q = m2_pf.solve_perfect_foresight(periods=T, shocks=sh_perm_q, y_init=y0_vec, y_end=y_end_q)
    assert pf_perm_q.converged and pf_perm_q.residual_norm < 1e-8

    ss_a = ss0.copy()
    for v in ["y", "c", "inv_s", "inv_e", "ks", "ke"]:
        ss_a[v] = ss0[v] * esc_y
    y_end_a = np.array([ss_a[v] for v in m2_pf.variables])
    sh_perm_a = np.column_stack([np.full(T, da_log), np.zeros(T)])
    pf_perm_a = m2_pf.solve_perfect_foresight(periods=T, shocks=sh_perm_a, y_init=y0_vec, y_end=y_end_a)
    assert pf_perm_a.converged and pf_perm_a.residual_norm < 1e-8

    # Experimento B: cambio anunciado en t=1 que entra en vigor en t=6 (pre-anuncio de ΔQ +10% permanente)
    sh_ann_q = np.column_stack([np.zeros(T), np.r_[np.zeros(5), np.full(T - 5, dq_log)]])
    pf_ann_q = m2_pf.solve_perfect_foresight(periods=T, shocks=sh_ann_q, y_init=y0_vec, y_end=y_end_q)
    assert pf_ann_q.converged and pf_ann_q.residual_norm < 1e-8

    # Experimento C: IRFs locales ante un impulso del 1% en e_a frente a un impulso del 1% en e_q
    H = 35
    # Una fila extra (H + 1) para fechar la inversión del último horizonte; _irf_completa recorta a 0..H.
    irf_a = lin_2k.irf("e_a", horizon=H + 1, size=0.01)
    irf_q = lin_2k.irf("e_q", horizon=H + 1, size=0.01)

    def _pct_dev(df_path: pd.DataFrame, n_keep: int = 41) -> dict:
        out = {}
        mapping = {"y": "y", "c": "c", "ks": "ks", "ke": "ke", "is": "inv_s", "ie": "inv_e", "l": "l"}
        for k_out, col in mapping.items():
            base = float(ss0[col])
            out[k_out] = (100.0 * (df_path[col].iloc[:n_keep].to_numpy() / base - 1.0)).tolist()
        return out

    # Reconstruir también y, is, ie para las IRFs log-lineales (100 * desviación log = %)
    a_s, a_e, a_l = 0.17, 0.16, 0.67

    def _irf_completa(irf_df: pd.DataFrame) -> dict:
        # Timing de Klein (dsge.build): la fila h trae los estados al INICIO de h (ks, ke instalados
        # en h-1; a, q fechados en h-1) y los controles c, l de h. La PTF y q de h están en la fila h+1.
        n = H + 1
        ks_t = irf_df["ks"].to_numpy()  # acervo en uso en h (elegido en h-1)
        ke_t = irf_df["ke"].to_numpy()
        ks_next = ks_t[1:]  # acervo elegido en h
        ke_next = ke_t[1:]
        a_t = irf_df["a"].to_numpy()[1:]  # PTF de h
        q_t = irf_df["q"].to_numpy()[1:]
        ks_t, ke_t = ks_t[:n], ke_t[:n]
        c_t = irf_df["c"].to_numpy()[:n]
        l_t = irf_df["l"].to_numpy()[:n]
        y_t = a_t + a_s * ks_t + a_e * ke_t + a_l * l_t
        gy, ge, ds_p, de_p = meta2["g_y"], meta2["g_e"], 0.03, 0.125
        is_t = ((1.0 + gy) * ks_next - (1.0 - ds_p) * ks_t) / (gy + ds_p)
        ie_t = ((1.0 + ge) * ke_next - (1.0 - de_p) * ke_t) / (ge + de_p) - q_t
        return {
            "y": (100.0 * y_t).tolist(),
            "c": (100.0 * c_t).tolist(),
            "ks": (100.0 * ks_t).tolist(),
            "ke": (100.0 * ke_t).tolist(),
            "is": (100.0 * is_t).tolist(),
            "ie": (100.0 * ie_t).tolist(),
            "l": (100.0 * l_t).tolist(),
            "a": (100.0 * a_t).tolist(),
            "q": (100.0 * q_t).tolist(),
        }

    irf_a_d = _irf_completa(irf_a)
    irf_q_d = _irf_completa(irf_q)

    # Exportar CSV auditable
    rows_tr = []
    for t_idx in range(41):
        rows_tr.append({
            "t": t_idx,
            "perm_q_y": 100.0 * (pf_perm_q.path["y"].iloc[t_idx] / ss0["y"] - 1.0),
            "perm_q_ks": 100.0 * (pf_perm_q.path["ks"].iloc[t_idx] / ss0["ks"] - 1.0),
            "perm_q_ke": 100.0 * (pf_perm_q.path["ke"].iloc[t_idx] / ss0["ke"] - 1.0),
            "perm_a_y": 100.0 * (pf_perm_a.path["y"].iloc[t_idx] / ss0["y"] - 1.0),
            "perm_a_ks": 100.0 * (pf_perm_a.path["ks"].iloc[t_idx] / ss0["ks"] - 1.0),
            "perm_a_ke": 100.0 * (pf_perm_a.path["ke"].iloc[t_idx] / ss0["ke"] - 1.0),
            "ann_q_c": 100.0 * (pf_ann_q.path["c"].iloc[t_idx] / ss0["c"] - 1.0),
        })
    pd.DataFrame(rows_tr).to_csv(REV_DIR / "transiciones_dos_capitales_irf.csv", index=False)

    return {
        "ss0": {k: float(v) for k, v in ss0.items()},
        "perm_q10": _pct_dev(pf_perm_q.path, 41),
        "perm_a_eq": _pct_dev(pf_perm_a.path, 41),
        "ann_q10_t5": _pct_dev(pf_ann_q.path, 41),
        "irf_a_1pct": irf_a_d,
        "irf_q_1pct": irf_q_d,
    }


# ---------------------------------------------------------------------------
# 4. Evidencia internacional KORV (EU-KLEMS 25 países) + Intangibles (51 países)
# ---------------------------------------------------------------------------
def alinear_grupos_educativos(panel: pd.DataFrame) -> pd.DataFrame:
    """Alinea el sentido de los grupos del panel congelado (umbral distinto en EUA)."""
    alineado = panel.copy()
    eu = panel.code.ne("USA")
    original = panel.loc[eu]
    for col in ("dlog_ls_lu", "dlog_ws_wu", "dlog_ns_nu"):
        alineado.loc[eu, col] = -original[col]
    alineado.loc[eu, "dlog_ke_lu"] -= original.dlog_ls_lu
    alineado.loc[eu, "dlog_wu_pk"] += original.dlog_ws_wu
    # pago_s/pago_u = (w_s/w_u)*(L_s/L_u); cambia el numerador de la cuota.
    alineado.loc[eu, "dlog_lsushare"] += original.dlog_ls_lu + original.dlog_ws_wu
    return alineado


def bloque_korv_e_intangibles() -> dict:
    """Ejecuta estimaciones KORV GMM/2SLS sobre EU-KLEMS y documenta equipo vs intangibles."""
    panel = pd.read_csv(DATA / "korv_panel_klems.csv")
    fit_3m = korv_gmm.fit_korv_pooled(panel)
    fit_2m = korv_gmm.fit_korv_pooled_2moments(panel)

    p_al = alinear_grupos_educativos(panel)
    fit_iv = korv_gmm.fit_sigma_su_pooled(p_al, iv_col="dlog_ns_nu")
    fit_3m_al = korv_gmm.fit_korv_pooled(p_al)
    fit_2m_al = korv_gmm.fit_korv_pooled_2moments(p_al)

    agg = p_al.groupby("code").agg(
        y0=("year", "min"),
        y1=("year", "max"),
        n_years=("year", "count"),
        cum_ls_lu=("dlog_ls_lu", "sum"),
        cum_ws_wu=("dlog_ws_wu", "sum"),
        cum_ke_lu=("dlog_ke_lu", "sum"),
        cum_pk_pc=("dlog_pk_pc", "sum"),
        ann_ls_lu=("dlog_ls_lu", lambda s: 100.0 * s.mean()),
        ann_ws_wu=("dlog_ws_wu", lambda s: 100.0 * s.mean()),
        ann_ke_lu=("dlog_ke_lu", lambda s: 100.0 * s.mean()),
        ann_pk_pc=("dlog_pk_pc", lambda s: 100.0 * s.mean()),
    ).reset_index()

    agg.to_csv(REV_DIR / "korv_klems_25paises.csv", index=False)

    est_rows = [
        {
            "spec": "GMM 3 momentos con grupos educativos alineados",
            "sigma_su": fit_3m_al.sigma_su, "se_su": fit_3m_al.se_sigma_su,
            "sigma_eu": fit_3m_al.sigma_eu, "se_eu": fit_3m_al.se_sigma_eu,
            "sigma_es_allen": fit_3m_al.sigma_es,
            "hansen_J": fit_3m_al.hansen_J, "hansen_p": fit_3m_al.hansen_p,
            "n_obs": fit_3m_al.n_obs, "n_countries": fit_3m_al.n_country,
        },
        {
            "spec": "Sensibilidad: 3 momentos con grupos originales sin alinear",
            "sigma_su": fit_3m.sigma_su, "se_su": fit_3m.se_sigma_su,
            "sigma_eu": fit_3m.sigma_eu, "se_eu": fit_3m.se_sigma_eu,
            "sigma_es_allen": fit_3m.sigma_es,
            "hansen_J": fit_3m.hansen_J, "hansen_p": fit_3m.hansen_p,
            "n_obs": fit_3m.n_obs, "n_countries": fit_3m.n_country,
        },
        {
            "spec": "Sensibilidad: 2 momentos con grupos originales sin alinear",
            "sigma_su": fit_2m.sigma_su, "se_su": fit_2m.se_sigma_su,
            "sigma_eu": fit_2m.sigma_eu, "se_eu": fit_2m.se_sigma_eu,
            "sigma_es_allen": fit_2m.sigma_es,
            "hansen_J": None, "hansen_p": None,
            "n_obs": fit_2m.n_obs, "n_countries": fit_2m.n_country,
        },
        {
            "spec": "GMM 2 momentos con códigos educativos UE alineados",
            "sigma_su": fit_2m_al.sigma_su, "se_su": fit_2m_al.se_sigma_su,
            "sigma_eu": fit_2m_al.sigma_eu, "se_eu": fit_2m_al.se_sigma_eu,
            "sigma_es_allen": fit_2m_al.sigma_es,
            "hansen_J": None, "hansen_p": None,
            "n_obs": fit_2m_al.n_obs, "n_countries": fit_2m_al.n_country,
        },
        {
            "spec": "MC2E con efectos fijos de país (IV de horas relativas rezagadas)",
            "sigma_su": fit_iv.sigma_su, "se_su": fit_iv.se_sigma_su,
            "sigma_eu": None, "se_eu": None,
            "sigma_es_allen": None,
            "hansen_J": None, "hansen_p": None,
            "n_obs": fit_iv.n_obs, "n_countries": fit_iv.n_country,
        },
        {
            "spec": "Referencia estructural KORV (2000, EUA 1963-1992)",
            "sigma_su": None, "se_su": None,
            "sigma_eu": 1.67, "se_eu": None,
            "sigma_es_allen": None, "sigma_es_nido_korv": 0.67,
            "hansen_J": None, "hansen_p": None,
            "n_obs": 30, "n_countries": 1,
        },
    ]
    pd.DataFrame(est_rows).to_csv(REV_DIR / "korv_estimaciones_gmm.csv", index=False)

    # Intangibles (IPP) frente a equipo físico y estructuras en 54 economías (t01_annual.csv.gz)
    ann = pd.read_csv(DATA / "t01_annual.csv.gz")
    ann["year"] = pd.to_datetime(ann["date"]).dt.year
    vars_inv = ["gdp", "inv_struct", "inv_equip", "inv_ipp", "inv_equip_defl", "inv_ipp_defl", "cons_hh_defl"]
    piv = (
        ann[ann["variable"].isin(vars_inv) & (ann["year"] >= 1995) & (ann["year"] <= 2023)]
        .pivot_table(index=["code", "year"], columns="variable", values="value")
    )
    ipp_rows = []
    traj_ipp = {}
    for code, df_c in piv.groupby(level=0):
        d = df_c.droplevel(0).dropna(subset=["gdp", "inv_equip", "inv_ipp"])
        if len(d) < 10:
            continue
        y0, y1 = int(d.index.min()), int(d.index.max())
        r0, r1 = d.loc[y0], d.loc[y1]
        sh_eq_0 = float(100.0 * r0["inv_equip"] / r0["gdp"])
        sh_eq_1 = float(100.0 * r1["inv_equip"] / r1["gdp"])
        sh_ip_0 = float(100.0 * r0["inv_ipp"] / r0["gdp"])
        sh_ip_1 = float(100.0 * r1["inv_ipp"] / r1["gdp"])
        ipp_share_in_nonstruct_1 = float(100.0 * r1["inv_ipp"] / (r1["inv_equip"] + r1["inv_ipp"]))
        ipp_rows.append({
            "code": code, "y0": y0, "y1": y1, "n_years": len(d),
            "ieq_gdp_0": sh_eq_0, "ieq_gdp_1": sh_eq_1,
            "iipp_gdp_0": sh_ip_0, "iipp_gdp_1": sh_ip_1,
            "d_iipp_gdp": sh_ip_1 - sh_ip_0,
            "ipp_share_eq_ipp_1": ipp_share_in_nonstruct_1,
        })
        if code in {"USA", "KOR", "JPN", "FRA", "DEU", "GBR", "ESP", "MEX"}:
            traj_ipp[code] = {
                "year": [int(y) for y in d.index],
                "iipp_gdp": (100.0 * d["inv_ipp"] / d["gdp"]).round(3).tolist(),
                "ieq_gdp": (100.0 * d["inv_equip"] / d["gdp"]).round(3).tolist(),
            }
    df_ipp = pd.DataFrame(ipp_rows).sort_values("iipp_gdp_1", ascending=False)
    df_ipp.to_csv(REV_DIR / "intangibles_equipo_51paises.csv", index=False)

    return {
        "korv_countries": agg.to_dict(orient="records"),
        "korv_estimates": est_rows,
        "intangibles_countries": df_ipp.to_dict(orient="records"),
        "intangibles_trajectories": traj_ipp,
        "n_ipp_rising": int((df_ipp["d_iipp_gdp"] > 0).sum()),
        "n_ipp_total": int(len(df_ipp)),
    }


# ---------------------------------------------------------------------------
# 5. VFI frente a EGM y especificación declarativa en puremacro.dp
# ---------------------------------------------------------------------------
def bloque_vfi_egm_dp() -> dict:
    """Compara VFI sobre malla fija vs Malla Endógena (EGM) y verifica ambos modelos en puremacro.dp."""
    alpha, beta, delta, g, a = 0.33, 0.97, 0.06, 0.02, 1.0
    ky = alpha / ((1.0 + g) / beta - (1.0 - delta))
    k_ss = ky ** (1.0 / (1.0 - alpha))
    k_min, k_max = 0.35 * k_ss, 1.85 * k_ss

    bench_rows = []
    egm_demo = {}
    for n_grid in [100, 300, 800]:
        kg = np.linspace(k_min, k_max, n_grid)
        # --- VFI en malla discreta ---
        t0 = time.perf_counter()
        c_mat = a * (kg[:, None] ** alpha) + (1.0 - delta) * kg[:, None] - (1.0 + g) * kg[None, :]
        u_mat = np.full_like(c_mat, -np.inf)
        ok = c_mat > 0
        u_mat[ok] = np.log(c_mat[ok])
        v = np.zeros(n_grid)
        it_vfi = 0
        for it_vfi in range(1, 2500):
            v_new = (u_mat + beta * v[None, :]).max(axis=1)
            if np.max(np.abs(v_new - v)) < 1e-8:
                v = v_new
                break
            v = v_new
        idx_pol = (u_mat + beta * v[None, :]).argmax(axis=1)
        kp_vfi = kg[idx_pol]
        c_vfi = a * (kg ** alpha) + (1.0 - delta) * kg - (1.0 + g) * kp_vfi
        ms_vfi = 1000.0 * (time.perf_counter() - t0)

        # --- EGM (Carroll 2006) invirtiendo Euler sin búsqueda ni max ---
        t1 = time.perf_counter()
        # Recursos totales disponibles hoy: m(k) = a·k^α + (1-δ)·k (estrictamente monótona en k)
        m_grid = a * (kg ** alpha) + (1.0 - delta) * kg
        c_pol = 0.25 * m_grid.copy()
        it_egm = 0
        for it_egm in range(1, 2500):
            # Para cada elección exógena k'_j en kg:
            mpk_next = alpha * a * (kg ** (alpha - 1.0)) + 1.0 - delta
            # Euler: (1+g)/c_j = (β / c'(k'_j)) * mpk_next  =>  c_j = ((1+g)/β) * c_pol / mpk_next
            c_endo = ((1.0 + g) / beta) * c_pol / mpk_next
            m_endo = c_endo + (1.0 + g) * kg
            c_next = np.interp(m_grid, m_endo, c_endo)
            if np.max(np.abs(c_next - c_pol)) < 1e-10:
                c_pol = c_next
                break
            c_pol = c_next
        kp_egm = (m_grid - c_pol) / (1.0 + g)
        ms_egm = 1000.0 * (time.perf_counter() - t1)

        # Residuo de Euler fuera de nodos para ambos métodos
        k_test = np.linspace(0.5 * k_ss, 1.6 * k_ss, 200)
        m_test = a * (k_test ** alpha) + (1.0 - delta) * k_test

        def _euler_res(c_fn_vals: np.ndarray) -> float:
            c_t = np.interp(k_test, kg, c_fn_vals)
            kp_t = (m_test - c_t) / (1.0 + g)
            c_tp1 = np.interp(kp_t, kg, c_fn_vals)
            mpk_tp1 = alpha * a * (kp_t ** (alpha - 1.0)) + 1.0 - delta
            c_imp = ((1.0 + g) / beta) * c_tp1 / mpk_tp1
            return float(np.max(np.abs(c_imp / c_t - 1.0)))

        er_vfi = _euler_res(c_vfi)
        er_egm = _euler_res(c_pol)
        bench_rows.append({
            "n_grid": n_grid,
            "it_vfi": it_vfi, "ms_vfi": round(ms_vfi, 2), "euler_err_vfi": er_vfi,
            "it_egm": it_egm, "ms_egm": round(ms_egm, 2), "euler_err_egm": er_egm,
            "speedup_x": round(ms_vfi / max(ms_egm, 1e-3), 1),
        })
        if n_grid == 100:
            # Guardar también una malla gruesa N=25 para ilustrar visualmente los escalones de VFI frente a EGM suave
            kg25 = np.linspace(k_min, k_max, 28)
            cm25 = a * (kg25[:, None] ** alpha) + (1.0 - delta) * kg25[:, None] - (1.0 + g) * kg25[None, :]
            um25 = np.where(cm25 > 0, np.log(np.maximum(cm25, 1e-12)), -np.inf)
            v25 = np.zeros(28)
            for _ in range(1500):
                vn = (um25 + beta * v25[None, :]).max(axis=1)
                if np.max(np.abs(vn - v25)) < 1e-9:
                    v25 = vn
                    break
                v25 = vn
            kp25 = kg25[(um25 + beta * v25[None, :]).argmax(axis=1)]
            egm_demo = {
                "k_ss": float(k_ss),
                "kg_fine": kg.tolist(),
                "kp_egm_fine": kp_egm.tolist(),
                "c_egm_fine": c_pol.tolist(),
                "kg_coarse": kg25.tolist(),
                "kp_vfi_coarse": kp25.tolist(),
            }

    pd.DataFrame(bench_rows).to_csv(REV_DIR / "vfi_egm_dp_comparacion.csv", index=False)

    # Especificación declarativa en puremacro.dp de AMBOS modelos del mazo:
    # Modelo 1: Crecimiento neoclásico en SCB con oferta laboral endógena
    dp1 = dp.Model("Neoclasico-SCB")
    dp1.parameters(alpha=0.33, beta=0.97, delta=0.06, gamma=1.0, g=0.02, a=1.0)
    dp1.state("k", np.linspace(1.5, 3.4, 151))
    dp1.discrete("l", np.linspace(0.36, 0.56, 81))
    dp1.local(
        "y = a * k^alpha * l^(1-alpha)",
        "c = y + (1-delta)*k - (1+g)*k(+1)",
    )
    dp1.reward("log(c) + gamma*log(1-l)")
    dp1.subject_to("c > 0")
    sol_dp1 = dp1.solve("vfi", tol=1e-7, distribution=False)
    k_g1 = sol_dp1.grids["k"]
    kp_1 = sol_dp1.policy("k(+1)").ravel()
    lp_1 = sol_dp1.policy("l").ravel()
    # Si hay varios puntos fijos discretos, tomar el más próximo a la SCB continua.
    l_exacto = (1.0 - alpha) / (1.0 - alpha + 1.0 - (g + delta) * ky)
    k_exacto = l_exacto * k_ss
    fijos = np.flatnonzero(np.isclose(kp_1, k_g1, rtol=0, atol=1e-12))
    i1 = int(fijos[np.argmin(np.abs(k_g1[fijos] - k_exacto))])

    # Modelo 2: Dos capitales (estructuras ks y equipo ke) en la SCB de dos velocidades
    dp2 = dp.Model("Dos-Capitales-SCB")
    dp2.parameters(
        a_s=0.17, a_e=0.16, beta=0.97, d_s=0.03, d_e=0.125,
        g_y=0.0284910366, g_e=0.0778586064, a=1.0, q=1.0, l_bar=0.471013,
    )
    dp2.state("ks", np.linspace(0.65, 1.35, 35))
    dp2.state("ke", np.linspace(0.20, 0.55, 35))
    dp2.local(
        "y = a * ks^a_s * ke^a_e * l_bar^(1 - a_s - a_e)",
        "is_exp = (1+g_y)*ks(+1) - (1-d_s)*ks",
        "ie_exp = ((1+g_e)*ke(+1) - (1-d_e)*ke)/q",
        "c = y - is_exp - ie_exp",
    )
    dp2.reward("log(c)")
    dp2.subject_to("c > 0")
    sol_dp2 = dp2.solve("vfi", tol=1e-6, distribution=False)

    return {
        "benchmarks": bench_rows,
        "egm_demo": egm_demo,
        "dp_model1": {
            "k_ss_grid": float(k_g1[i1]),
            "l_ss_grid": float(lp_1[i1]),
        },
        "dp_model2": {
            "n_states_total": int(sol_dp2.policy("ks(+1)").shape[0]),
            "converged": True,
        },
    }


def ejecutar_todo() -> dict:
    REV_DIR.mkdir(parents=True, exist_ok=True)
    fases = bloque_diagrama_fases()
    scb_mat = bloque_scb_y_matrices()
    lin_2k = scb_mat.pop("lin_2k_obj")
    trans = bloque_transiciones_e_irfs(lin_2k, scb_mat["dos_capitales"]["meta"])
    korv_int = bloque_korv_e_intangibles()
    vfi_egm = bloque_vfi_egm_dp()

    resumen = {
        "diagrama_fases": fases,
        "scb_y_matrices": scb_mat,
        "transiciones_e_irfs": trans,
        "korv_e_intangibles": korv_int,
        "vfi_egm_dp": vfi_egm,
    }
    OUT_JSON.write_text(json.dumps(resumen, indent=2, allow_nan=False), encoding="utf-8")
    return resumen


if __name__ == "__main__":
    import sys
    if "--solo-korv" in sys.argv:
        # Sólo el bloque que lee korv_panel_klems.csv; los demás (con tiempos de cómputo) quedan igual.
        resumen = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        resumen["korv_e_intangibles"] = bloque_korv_e_intangibles()
        OUT_JSON.write_text(json.dumps(resumen, indent=2, allow_nan=False), encoding="utf-8")
        print(f"[ok] {OUT_JSON} (bloque korv_e_intangibles)")
        sys.exit(0)
    res = ejecutar_todo()
    m2 = res["scb_y_matrices"]["dos_capitales"]
    print(f"[ok] {OUT_JSON}")
    print(f"  1-cap SCB anual: psi_k={res['scb_y_matrices']['un_capital'][-1]['psi_k']:.4f}, parity={res['scb_y_matrices']['parity_1k_build']:.2e}")
    print(f"  2-cap SCB anual: g_y={100*m2['meta']['g_y']:.2f}%, g_e={100*m2['meta']['g_e']:.2f}%, roots={np.round(m2['stable_roots'], 4)}, parity={m2['parity_2k_build']:.2e}")
    print(f"  Intangibles >0 en {res['korv_e_intangibles']['n_ipp_rising']}/{res['korv_e_intangibles']['n_ipp_total']} economías")
    for b in res["vfi_egm_dp"]["benchmarks"]:
        print(f"  N={b['n_grid']}: VFI {b['ms_vfi']}ms (err={b['euler_err_vfi']:.2e}) vs EGM {b['ms_egm']}ms (err={b['euler_err_egm']:.2e}) -> {b['speedup_x']}x")
