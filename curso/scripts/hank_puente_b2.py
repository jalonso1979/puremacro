"""Mazo B2: IRFs del modelo NK de 3 ecuaciones y puente RANK <-> HANK.

Calcula:
1. IRFs de ``modelos/new_keynesian_3eq.mod`` ante choque monetario (eps_i),
   choque de tasa natural / demanda (eps_rn) y choque de costos (eps_u),
   resuelto vía ``puremacro.dsge.load_mod``.
2. Contraste RANK vs. HANK en espacio de secuencias (``puremacro.models.hank_sequence_space``)
   ante un recorte expansivo de política monetaria (-25 pb trimestrales, rho=0.7),
   descomponiendo exactamente el consumo agregado HANK en canal directo (``M_r dr``)
   y canal indirecto de equilibrio general (``M_Y dY``), tanto en 1 activo como en 2 activos.

Uso:
    python3 -m scripts.hank_puente_b2
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from puremacro.dsge import load_mod
from puremacro.models.hank_sequence_space import (
    _ge_matrices,
    solve_hank_sequence_space,
    solve_two_asset_hank_sequence_space,
)

RAIZ = Path(__file__).resolve().parent.parent
DATA = RAIZ / "data_curso"
SALIDA_DEF = DATA / "b2_nk_hank_irfs.json"


def _nk_3eq_irfs(horizonte: int = 16) -> dict:
    """Extrae y reescala a porcentaje anualizado (pi, i) las IRFs de new_keynesian_3eq.mod."""
    m = load_mod(str(RAIZ / "modelos" / "new_keynesian_3eq.mod"))
    res = m.stoch_simul(order=1, irf=horizonte)
    irf = res.irfs

    # Para mostrar tasas trimestrales como % anualizado (x 400) y brecha en % (x 100):
    def extraer(suf: str, factor: float = 1.0) -> dict[str, list[float]]:
        return {
            "y_gap": (100.0 * factor * irf[f"y_gap_{suf}"].to_numpy()).tolist(),
            "pi_anual": (400.0 * factor * irf[f"pi_{suf}"].to_numpy()).tolist(),
            "i_anual": (400.0 * factor * irf[f"i_{suf}"].to_numpy()).tolist(),
        }

    # eps_i en .mod es +25 pb -> multiplicamos por +1; eps_rn y eps_u son +50 pb
    return {
        "t": list(range(horizonte)),
        "monetario": extraer("eps_i", 1.0),
        "demanda": extraer("eps_rn", 1.0),
        "oferta": extraer("eps_u", 1.0),
    }


def _rank_benchmark(
    T: int = 40,
    beta: float = 0.985,
    gamma: float = 1.0,
    phi_pi: float = 1.5,
    kappa: float = 0.1,
    shock_magnitude: float = -0.0025,
    shock_rho: float = 0.7,
) -> dict:
    """Resuelve el mismo bloque RANK Euler + NKPC + Taylor sobre idéntica matriz GE."""
    _, M_r_Y = _ge_matrices(T, beta, kappa, phi_pi)
    shock_seq = shock_magnitude * (shock_rho ** np.arange(T))
    # Euler lineal en secuencias (en desviaciones proporcionales de C):
    # c_t = -(1/gamma) * sum_{k>=t} r_k, luego J_rank_r[t, k] = -(1/gamma) si k >= t
    J_rank_r = -np.triu(np.ones((T, T))) / gamma
    # Sistema: (I - J_rank_r @ M_r_Y) dC_pct = J_rank_r @ shock_seq
    dY_pct = np.linalg.solve(np.eye(T) - J_rank_r @ M_r_Y, J_rank_r @ shock_seq)
    dr = M_r_Y @ dY_pct + shock_seq
    res_euler = np.max(np.abs(dY_pct - J_rank_r @ dr))
    if res_euler > 1e-11:
        raise ArithmeticError(f"Residuo Euler RANK inesperado: {res_euler}")
    return {
        "dC_pct": (100.0 * dY_pct).tolist(),
        "dr_bps": (10000.0 * dr).tolist(),
    }


def main(salida: Path = SALIDA_DEF) -> dict:
    T = 40
    params = {
        "T": T,
        "beta": 0.985,
        "gamma": 1.0,
        "r_ss": 0.01,
        "phi_pi": 1.5,
        "kappa": 0.1,
        "shock_magnitude": -0.0025,
        "shock_rho": 0.7,
    }
    nk3 = _nk_3eq_irfs(16)
    rank = _rank_benchmark(**{k: params[k] for k in ("T", "beta", "gamma", "phi_pi", "kappa", "shock_magnitude", "shock_rho")})

    h1 = solve_hank_sequence_space(**params)
    c1_ss = float(h1.steady_state_consumption)
    dir1 = h1.jacobian_c_r @ h1.irf_rate
    ind1 = h1.jacobian_c_y @ h1.irf_output
    res1 = float(np.max(np.abs(h1.irf_consumption - (dir1 + ind1))))
    if res1 > 1e-10:
        raise ArithmeticError(f"Descomposición 1-activo no cierra: {res1}")

    h2 = solve_two_asset_hank_sequence_space(
        T=T,
        phi_pi=1.5,
        kappa=0.1,
        shock_magnitude=-0.0025,
        shock_rho=0.7,
    )
    c2_ss = float(h2.steady_state["C"])
    dir2 = h2.jacobian_c_rb @ h2.irf_rate_b + h2.jacobian_c_ra @ h2.irf_rate_a
    ind2 = h2.jacobian_c_y @ h2.irf_output
    res2 = float(np.max(np.abs(h2.irf_consumption - (dir2 + ind2))))
    if res2 > 1e-10:
        raise ArithmeticError(f"Descomposición 2-activos no cierra: {res2}")

    # Acumulados en horizonte completo T=40 (%-trimestres)
    out = {
        "nk_3eq": nk3,
        "t_hank": list(range(T)),
        "parametros_hank": params,
        "rank": rank,
        "hank_1_activo": {
            "mpc_media": round(float(h1.steady_state_mpc), 4),
            "mpc_deciles": [round(float(x), 4) for x in h1.mpc_distribution.to_numpy()],
            "residuo_descomp": res1,
            "dC_pct": (100.0 * h1.irf_consumption / c1_ss).tolist(),
            "directo_pct": (100.0 * dir1 / c1_ss).tolist(),
            "indirecto_pct": (100.0 * ind1 / c1_ss).tolist(),
            "dr_bps": (10000.0 * h1.irf_rate).tolist(),
            "cuota_indirecta_acum": round(float(ind1.sum() / h1.irf_consumption.sum()), 4),
        },
        "hank_2_activos": {
            "mpc_media": round(float(h2.steady_state["mpc"]), 4),
            "htm_share": round(float(h2.steady_state["htm_share"]), 4),
            "wealthy_htm_share": round(float(h2.steady_state["wealthy_htm_share"]), 4),
            "residuo_descomp": res2,
            "dC_pct": (100.0 * h2.irf_consumption / c2_ss).tolist(),
            "directo_pct": (100.0 * dir2 / c2_ss).tolist(),
            "indirecto_pct": (100.0 * ind2 / c2_ss).tolist(),
            "cuota_indirecta_acum": round(float(ind2.sum() / h2.irf_consumption.sum()), 4),
        },
    }
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(
        f"RANK vs HANK (-25 pb): IMPACT RANK={rank['dC_pct'][0]:+.3f}% | "
        f"HANK-1A={out['hank_1_activo']['dC_pct'][0]:+.3f}% "
        f"(cuota ind. acum={100*out['hank_1_activo']['cuota_indirecta_acum']:.1f}%) | "
        f"HANK-2A={out['hank_2_activos']['dC_pct'][0]:+.3f}% "
        f"(cuota ind. acum={100*out['hank_2_activos']['cuota_indirecta_acum']:.1f}%, "
        f"W-HtM={100*out['hank_2_activos']['wealthy_htm_share']:.1f}%)"
    )
    return out


if __name__ == "__main__":
    main()
