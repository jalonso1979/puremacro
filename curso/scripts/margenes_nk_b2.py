"""Mazo B2: Estimación empírica propia de márgenes con datos del curso.

Calcula y contrasta tres piezas reproducibles:
1. Participación laboral cruda frente al ajuste por autoempleo (Gollin) en cuentas
   nacionales de la OCDE (``oecd_ana_actividad.csv`` + ``qna_renta.csv``) para
   Estados Unidos, México, Alemania y Reino Unido (2010–2019), imponiendo ``alpha=1/3``.
2. Estimación primal de Hall (1988) para Estados Unidos usando los datos de
   Fernald (``quarterly_tfp.xlsx``) con y sin control por utilización de capacidad,
   más variables instrumentales con choques narrativos de defensa de Ramey y Zubairy
   (``rz2018.csv``), reportando error estándar y estadístico F de primera etapa.
3. Resumen explícito de qué falta (microdatos de estados financieros a nivel firma
   o censos económicos) para estimar márgenes micro a la De Loecker–Eeckhout–Unger.

Uso:
    python3 -m scripts.margenes_nk_b2
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
DATA = RAIZ / "data_curso"
SALIDA_DEF = DATA / "b2_margenes_estimados.json"


def _gollin_paises(
    paises: tuple[str, ...] = ("USA", "DEU", "GBR", "MEX"),
    inicio: int = 2010,
    fin: int = 2019,
    alpha: float = 1.0 / 3.0,
) -> list[dict]:
    """Calcula labor share y margen implícito (1-alpha)/s_L crudo y ajustado."""
    oa = pd.read_csv(DATA / "oecd_ana_actividad.csv")
    qr = pd.read_csv(DATA / "qna_renta.csv")
    qr["year"] = pd.to_datetime(qr["date"]).dt.year
    qra = (
        qr.groupby(["code", "year"])[
            ["gdp_income", "comp_emp", "surplus_mixed", "taxes_prod_imp_net"]
        ]
        .sum(min_count=4)
        .reset_index()
    )
    m = oa.merge(qra, on=["code", "year"], how="inner")
    m = m[(m["year"] >= inicio) & (m["year"] <= fin)].copy()

    filas = []
    for cc in paises:
        sub = m[m["code"] == cc].dropna(
            subset=["comp_emp", "va_total", "emp", "emp_employees"]
        )
        ls_raw = float((sub["comp_emp"] / sub["va_total"]).mean())
        ls_gollin = float(
            (sub["comp_emp"] * (sub["emp"] / sub["emp_employees"]) / sub["va_total"]).mean()
        )
        self_share = float((sub["emp_selfemp"] / sub["emp"]).mean())
        m_raw = (1.0 - alpha) / ls_raw
        m_gollin = (1.0 - alpha) / ls_gollin
        filas.append(
            {
                "pais": cc,
                "n_anios": int(len(sub)),
                "self_emp_pct": round(100.0 * self_share, 2),
                "ls_crudo": round(ls_raw, 4),
                "ls_gollin": round(ls_gollin, 4),
                "M_crudo": round(m_raw, 3),
                "M_gollin": round(m_gollin, 3),
            }
        )
    return filas


def _ols(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mínimos cuadrados ordinarios con errores estándar homocedásticos y HC1."""
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ beta
    n, k = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    meat = X.T @ ((u[:, None] ** 2) * X)
    vcov_hc1 = (n / (n - k)) * xtx_inv @ meat @ xtx_inv
    return beta, np.sqrt(np.diag(vcov_hc1))


def _tsls(
    Z: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    n_controls: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """MC2E con errores estándar HC1 y F parcial de primera etapa."""
    Pz = Z @ np.linalg.pinv(Z.T @ Z) @ Z.T
    X_hat = Pz @ X
    beta = np.linalg.lstsq(X_hat, y, rcond=None)[0]
    u = y - X @ beta
    n, k = X.shape
    xhat_inv = np.linalg.inv(X_hat.T @ X_hat)
    meat = X_hat.T @ ((u[:, None] ** 2) * X_hat)
    vcov_hc1 = (n / (n - k)) * xhat_inv @ meat @ xhat_inv
    se = np.sqrt(np.diag(vcov_hc1))

    # F parcial del regresor endógeno (columna 1) sobre instrumentos excluidos
    W = Z[:, :n_controls]
    M_w = np.eye(n) - W @ np.linalg.pinv(W.T @ W) @ W.T
    x_endog_perp = M_w @ X[:, 1]
    Z_excl_perp = M_w @ Z[:, n_controls:]
    b1 = np.linalg.lstsq(Z_excl_perp, x_endog_perp, rcond=None)[0]
    u1 = x_endog_perp - Z_excl_perp @ b1
    q = Z.shape[1] - n_controls
    f_stat = ((np.sum(x_endog_perp ** 2) - np.sum(u1 ** 2)) / q) / (
        np.sum(u1 ** 2) / (n - Z.shape[1])
    )
    return beta, se, float(f_stat)


def _hall_eeuu() -> dict:
    """Estimación primal de Hall (1988) con datos Fernald + Ramey–Zubairy."""
    df = pd.read_excel(
        DATA / "quarterly_tfp.xlsx", sheet_name="quarterly", header=1
    ).copy()
    df = df.loc[df["date"].astype(str).str.match(r"^\d{4}:Q\d$")].copy()
    df["yq"] = pd.PeriodIndex(
        df["date"].str.replace(":", "", regex=False), freq="Q"
    )
    df = df.dropna(subset=["dY", "dhours", "dk", "dLQ", "alpha", "dutil"])

    rz = pd.read_csv(DATA / "rz2018.csv")
    rz["yq"] = pd.to_datetime(rz["date"]).dt.to_period("Q")
    m = df.merge(rz[["yq", "news", "ngdp"]], on="yq", how="inner")

    sl = 1.0 - m["alpha"]
    m["dl"] = m["dhours"] + m["dLQ"]
    m["y_k"] = m["dY"] - m["dk"]
    m["x_h"] = sl * (m["dl"] - m["dk"])
    m["iv_news"] = (m["news"] / m["ngdp"].shift(1)) * 100.0
    sub = (
        m.dropna(subset=["iv_news", "y_k", "x_h", "dutil"])
        .loc[lambda d: d["yq"] <= "2015Q4"]
        .copy()
    )
    for k in range(4):
        sub[f"z{k}"] = sub["iv_news"].shift(k)
    sub = sub.dropna().copy()

    n = len(sub)
    y = sub["y_k"].to_numpy()
    ones = np.ones(n)
    x = sub["x_h"].to_numpy()
    u_util = sub["dutil"].to_numpy()
    Z_lags = np.column_stack([sub[f"z{k}"].to_numpy() for k in range(4)])

    specs = []
    b, se = _ols(np.column_stack([ones, x]), y)
    specs.append(
        {"especificacion": "MCO sin utilización", "M": float(b[1]), "ee": float(se[1]), "F": None}
    )

    b, se = _ols(np.column_stack([ones, x, u_util]), y)
    specs.append(
        {"especificacion": "MCO con utilización", "M": float(b[1]), "ee": float(se[1]), "F": None}
    )

    b, se, f_val = _tsls(
        np.column_stack([ones, Z_lags]),
        np.column_stack([ones, x]),
        y,
        n_controls=1,
    )
    specs.append(
        {"especificacion": "Hall IV (defensa)", "M": float(b[1]), "ee": float(se[1]), "F": round(f_val, 2)}
    )

    # En TSLS con utilización como control exógeno: [1, u_util, x] y [1, u_util, Z_lags]
    b, se, f_val = _tsls(
        np.column_stack([ones, u_util, Z_lags]),
        np.column_stack([ones, x, u_util]),
        y,
        n_controls=2,
    )
    specs.append(
        {"especificacion": "Hall IV + utilización", "M": float(b[1]), "ee": float(se[1]), "F": round(f_val, 2)}
    )

    return {
        "muestra": f"{sub['yq'].min()}–{sub['yq'].max()}",
        "n_obs": int(n),
        "estimaciones": specs,
    }


def main(salida: Path = SALIDA_DEF) -> dict:
    gollin = _gollin_paises()
    hall = _hall_eeuu()
    res = {
        "fuentes": {
            "oecd": ["data_curso/oecd_ana_actividad.csv", "data_curso/qna_renta.csv"],
            "hall": ["data_curso/quarterly_tfp.xlsx", "data_curso/rz2018.csv"],
        },
        "alpha_supuesto": 1.0 / 3.0,
        "gollin_paises": gollin,
        "hall_eeuu": hall,
    }
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print("Gollin (2010–2019, alpha=1/3):")
    for r in gollin:
        print(
            f"  {r['pais']}: self={r['self_emp_pct']}%  "
            f"s_L {r['ls_crudo']}->{r['ls_gollin']}  "
            f"M {r['M_crudo']}->{r['M_gollin']}"
        )
    print(f"Hall EEUU ({hall['muestra']}, n={hall['n_obs']}):")
    for s in hall["estimaciones"]:
        f_txt = f", F={s['F']:.2f}" if s["F"] is not None else ""
        print(f"  {s['especificacion']}: M={s['M']:.3f} (ee={s['ee']:.3f}){f_txt}")
    return res


if __name__ == "__main__":
    main()
