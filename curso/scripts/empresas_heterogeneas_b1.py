"""Modelo de empresas heterogéneas con costos de ajuste no convexos (Mazo 7, Apéndice).

Inspirado en Cooper y Haltiwanger (2006), Khan y Thomas (2008) y Bloom (2009).
Cada planta i con capital k y productividad idiosincrática z elige si ajustar
su capital pagando un costo fijo aleatorio xi ~ U[0, F_max] (o costo fijo F) y
enfrentando irreversibilidad parcial (precio de reventa p_S < 1).
La solución por VFI y distribución estacionaria (Young) reproduce:
  - Inacción (|I/K| < 1%),
  - Picos positivos (I/K > 20%) y negativos (I/K < -20%),
  - Baja autocorrelación anual de I/K respecto al modelo puramente convexo,
  - Y caída de la inversión agregada ("wait-and-see") cuando aumenta la
    dispersión esperada de la productividad futura manteniendo fijo z hoy.

Ejecutar desde MAV: python scripts/empresas_heterogeneas_b1.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from puremacro.vfi import markov_stationary, rouwenhorst


def _transicion_mps(z_grid: np.ndarray, P_base: np.ndarray, escala: float = 1.65) -> np.ndarray:
    """Construye una matriz de transición más dispersa preservando E[z'|z] exactamente."""
    n_z = len(z_grid)
    log_z = np.log(z_grid)
    P_high = np.zeros_like(P_base)
    for idx in range(n_z):
        mean_cond = float(P_base[idx] @ z_grid)
        # Discretizamos innovación más ancha centrada en media condicional log, ajustando drift para E[z'|z]=mean_cond
        mu_log = float(P_base[idx] @ log_z)
        sd_base = float(np.sqrt(np.maximum(1e-8, P_base[idx] @ ((log_z - mu_log) ** 2))))
        sd_new = escala * sd_base
        # Pesos gaussianos sobre los mismos nodos z_grid con re-escalamiento exponencial para preservar media exacta
        scores = -0.5 * ((log_z - mu_log) / sd_new) ** 2
        # Ajuste exponencial (tilting) para empatar E[z'|z] == mean_cond
        lo, hi = -20.0, 20.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            w = np.exp(scores + mid * (z_grid - mean_cond) - np.max(scores + mid * (z_grid - mean_cond)))
            w /= w.sum()
            if float(w @ z_grid) < mean_cond:
                lo = mid
            else:
                hi = mid
        mid = 0.5 * (lo + hi)
        w = np.exp(scores + mid * (z_grid - mean_cond) - np.max(scores + mid * (z_grid - mean_cond)))
        P_high[idx] = w / w.sum()
    return P_high


def resolver_empresas(
    *,
    beta: float = 0.96,          # Frecuencia anual para contrastar con Cooper-Haltiwanger (2006)
    alpha_k: float = 0.58,       # Curvatura del beneficio operativo respecto a k (Cooper-Haltiwanger: ~0.55-0.65)
    delta: float = 0.08,         # Depreciación anual de planta
    rho_z: float = 0.65,         # Persistencia anual de productividad de planta
    sigma_z: float = 0.22,       # Desviación estándar de innovación idiosincrática
    f_max: float = 0.0014,       # Cota superior del costo fijo aleatorio xi ~ U[0, f_max] * Pi(k,z)
    precio_venta: float = 0.82,  # Precio de reventa p_S < 1 (irreversibilidad parcial)
    costo_cuad: float = 0.015,   # Costo cuadrático suave complementario (modelo mixto CH)
    n_k: int = 81,
    n_z: int = 11,
    P_override: np.ndarray | None = None,
):
    """Resuelve V(k, z) con costo fijo aleatorio U[0, f_max] e irreversibilidad parcial."""
    z_log, P_base = rouwenhorst(n_z, rho_z, sigma_z)
    pi_z = markov_stationary(P_base)
    z_raw = np.exp(z_log)
    z_grid = z_raw / float(pi_z @ z_raw)
    P_z = P_base if P_override is None else P_override

    k_star_mid = (alpha_k / (1.0 / beta - 1.0 + delta)) ** (1.0 / (1.0 - alpha_k))
    k_min = 0.12 * k_star_mid
    k_max = 3.50 * k_star_mid
    k_grid = np.geomspace(k_min, k_max, n_k)

    Pi = (k_grid[:, None] ** alpha_k) * z_grid[None, :]  # (n_k, n_z)
    k_dep = (1.0 - delta) * k_grid[:, None]
    inv_mat = k_grid[None, :] - k_dep
    precio_mat = np.where(inv_mat >= 0.0, 1.0, precio_venta)
    gasto_inv = precio_mat * inv_mat
    cuad_mat = 0.5 * costo_cuad * ((inv_mat / k_grid[:, None]) ** 2) * k_grid[:, None]

    k_inacc = np.clip((1.0 - delta) * k_grid, k_min, k_max)
    idx_hi = np.searchsorted(k_grid, k_inacc, side="right").clip(1, n_k - 1)
    idx_lo = idx_hi - 1
    w_hi = (k_inacc - k_grid[idx_lo]) / (k_grid[idx_hi] - k_grid[idx_lo])
    w_lo = 1.0 - w_hi

    # Con xi ~ U[0, f_max] * Pi(k,z), el umbral es xi_bar = min(f_max, max(0, gan_bruta / Pi))
    # Valor esperado = V_inacc + E[max(0, gan_bruta - xi*Pi)] = V_inacc + (prob * gan_bruta - 0.5 * f_max * prob^2 * Pi)
    V = Pi / (1.0 - beta)
    costo_escala = np.maximum(1e-8, f_max * Pi)

    for _ in range(1500):
        EV = V @ P_z.T
        EV_inacc = w_lo[:, None] * EV[idx_lo, :] + w_hi[:, None] * EV[idx_hi, :]
        V_inacc = Pi + beta * EV_inacc

        obj_adj = -gasto_inv[:, :, None] - cuad_mat[:, :, None] + beta * EV[None, :, :]
        best_j = np.argmax(obj_adj, axis=1)
        best_adj_val = np.take_along_axis(obj_adj, best_j[:, None, :], axis=1)[:, 0, :]
        V_adj_bruto = Pi + best_adj_val

        ganancia = np.maximum(0.0, V_adj_bruto - V_inacc)
        prob_adj = np.minimum(1.0, ganancia / costo_escala)
        # E[max(0, G - xi)] = prob_adj * G - 0.5 * costo_escala * prob_adj^2
        V_new = V_inacc + prob_adj * ganancia - 0.5 * costo_escala * (prob_adj ** 2)
        if float(np.max(np.abs(V_new - V))) < 1e-8:
            V = V_new
            break
        V = V_new

    EV = V @ P_z.T
    EV_inacc = w_lo[:, None] * EV[idx_lo, :] + w_hi[:, None] * EV[idx_hi, :]
    V_inacc = Pi + beta * EV_inacc
    obj_adj = -gasto_inv[:, :, None] - cuad_mat[:, :, None] + beta * EV[None, :, :]
    best_j = np.argmax(obj_adj, axis=1)
    best_adj_val = np.take_along_axis(obj_adj, best_j[:, None, :], axis=1)[:, 0, :]
    V_adj_bruto = Pi + best_adj_val
    ganancia = np.maximum(0.0, V_adj_bruto - V_inacc)
    prob_adj = np.minimum(1.0, ganancia / costo_escala)

    ik_adj = (k_grid[best_j] - k_dep) / k_grid[:, None]
    i_adj = k_grid[best_j] - k_dep

    # Distribución estacionaria con probabilidad de ajuste prob_adj(i, z)
    mu = np.full((n_k, n_z), 1.0 / (n_k * n_z))
    for _ in range(2000):
        mu_next_k = np.zeros_like(mu)
        for i in range(n_k):
            for z_idx in range(n_z):
                m = mu[i, z_idx]
                if m == 0.0:
                    continue
                pa = float(prob_adj[i, z_idx])
                if pa > 0.0:
                    mu_next_k[best_j[i, z_idx], z_idx] += m * pa
                if pa < 1.0:
                    mu_next_k[idx_lo[i], z_idx] += m * (1.0 - pa) * w_lo[i]
                    mu_next_k[idx_hi[i], z_idx] += m * (1.0 - pa) * w_hi[i]
        mu_new = mu_next_k @ P_z
        if float(np.max(np.abs(mu_new - mu))) < 1e-11:
            mu = mu_new
            break
        mu = mu_new

    # Momentos micro ponderando por prob_adj (ajusta) y (1 - prob_adj) (inacción I=0)
    inaccion_pct = 100.0 * float(np.sum(mu * ((1.0 - prob_adj) + prob_adj * (np.abs(ik_adj) < 0.01))))
    pico_pos_pct = 100.0 * float(np.sum(mu * prob_adj * (ik_adj > 0.20)))
    pico_neg_pct = 100.0 * float(np.sum(mu * prob_adj * (ik_adj < -0.20)))

    ik_exp = prob_adj * ik_adj
    ik_medio_pct = 100.0 * float(np.sum(mu * ik_exp))

    # Autocorrelación anual exacta de I/K considerando realizaciones de costo fijo independientes
    ik_next_exp = np.zeros_like(ik_adj)
    for i in range(n_k):
        for z_idx in range(n_z):
            j = best_j[i, z_idx]
            e_adj = float(P_z[z_idx] @ ik_exp[j, :])
            e_inacc = float(w_lo[i] * (P_z[z_idx] @ ik_exp[idx_lo[i], :]) + w_hi[i] * (P_z[z_idx] @ ik_exp[idx_hi[i], :]))
            ik_next_exp[i, z_idx] = prob_adj[i, z_idx] * e_adj + (1.0 - prob_adj[i, z_idx]) * e_inacc

    e_ik = float(np.sum(mu * ik_exp))
    e_ik2 = float(np.sum(mu * prob_adj * (ik_adj ** 2)))
    var_ik = e_ik2 - e_ik ** 2
    cov_ik = float(np.sum(mu * (ik_exp - e_ik) * (ik_next_exp - e_ik)))
    corr_ik_1 = cov_ik / var_ik if var_ik > 1e-14 else np.nan

    k_agg = float(np.sum(mu * k_grid[:, None]))
    i_agg = float(np.sum(mu * prob_adj * i_adj))

    return {
        "k_grid": k_grid,
        "z_grid": z_grid,
        "P_z": P_z,
        "V": V,
        "prob_adj": prob_adj,
        "best_j": best_j,
        "k_prime_adj": k_grid[best_j],
        "k_prime_esp": prob_adj * k_grid[best_j] + (1.0 - prob_adj) * k_inacc[:, None],
        "ik_adj": ik_adj,
        "i_adj": i_adj,
        "mu": mu,
        "inaccion_pct": inaccion_pct,
        "pico_pos_pct": pico_pos_pct,
        "pico_neg_pct": pico_neg_pct,
        "ik_medio_pct": ik_medio_pct,
        "corr_ik_1": corr_ik_1,
        "k_agg": k_agg,
        "i_agg": i_agg,
    }


def experimento_incertidumbre():
    """Compara economía base, solo costo cuadrático, y choque de incertidumbre futura (Bloom)."""
    base = resolver_empresas()
    solo_cuad = resolver_empresas(f_max=0.0, precio_venta=1.0, costo_cuad=1.60)
    P_mps = _transicion_mps(base["z_grid"], base["P_z"], escala=1.80)
    # Choque Bloom: misma productividad hoy (z_grid), mayor incertidumbre mañana (P_mps)
    incert = resolver_empresas(P_override=P_mps)

    # Impacto inmediato en t=0 sobre la distribución inicial mu_base (mismo z hoy!)
    i_impacto = float(np.sum(base["mu"] * incert["prob_adj"] * incert["i_adj"]))
    caida_i_pct = 100.0 * (i_impacto / base["i_agg"] - 1.0)
    inacc_impacto_pct = 100.0 * float(np.sum(base["mu"] * ((1.0 - incert["prob_adj"]) + incert["prob_adj"] * (np.abs(incert["ik_adj"]) < 0.01))))

    resumen = pd.DataFrame({
        "Mixto no convexo": {
            "Inacción (|I/K|<1%, %)": base["inaccion_pct"],
            "Pico pos. (I/K>20%, %)": base["pico_pos_pct"],
            "Pico neg. (I/K<-20%, %)": base["pico_neg_pct"],
            "Media I/K (%)": base["ik_medio_pct"],
            "Autocorr(I/K)": base["corr_ik_1"],
        },
        "Solo cuadrático": {
            "Inacción (|I/K|<1%, %)": solo_cuad["inaccion_pct"],
            "Pico pos. (I/K>20%, %)": solo_cuad["pico_pos_pct"],
            "Pico neg. (I/K<-20%, %)": solo_cuad["pico_neg_pct"],
            "Media I/K (%)": solo_cuad["ik_medio_pct"],
            "Autocorr(I/K)": solo_cuad["corr_ik_1"],
        },
        "Datos CH (2006)": {
            "Inacción (|I/K|<1%, %)": 8.1,
            "Pico pos. (I/K>20%, %)": 18.6,
            "Pico neg. (I/K<-20%, %)": 1.8,
            "Media I/K (%)": 12.2,
            "Autocorr(I/K)": 0.058,
        },
    })
    return base, solo_cuad, incert, resumen, {
        "caida_i_impacto_pct": caida_i_pct,
        "inaccion_base_pct": base["inaccion_pct"],
        "inaccion_incert_pct": inacc_impacto_pct,
    }


if __name__ == "__main__":
    base, solo_cuad, incert, resumen, impacto = experimento_incertidumbre()
    print("=== Empresas heterogéneas: micro momentos ===")
    print(resumen.round(3).to_string())
    print("Impacto inmediato del choque de incertidumbre (wait-and-see):", {k: round(v, 3) for k, v in impacto.items()})
