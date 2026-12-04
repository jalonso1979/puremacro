#!/usr/bin/env python3
"""Cálculos reproducibles del Mazo 1 (Slides01mav.tex -> Slides1.pdf).

Ejecutar desde la raíz del repositorio:
    XDG_CACHE_HOME=/tmp/cache MPLCONFIGDIR=/tmp/mpl python3 -m scripts.hechos_estilizados_a1

Genera tablas verificadas en reviews/2026-11-30-slides01/*.csv y el resumen
estructurado notebooks/data_curso/a1_hechos_estilizados.json para figuras_curso.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from puremacro.cycles import hamilton_filter
from puremacro.data import hp_filter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "notebooks" / "data_curso"
OUT_REV = ROOT / "reviews" / "2026-11-30-slides01"


def registros(frame: pd.DataFrame) -> list[dict]:
    """Representa observaciones faltantes con null en el archivo JSON."""
    datos = frame.reset_index()
    return datos.astype(object).where(datos.notna(), None).to_dict(orient="records")


def ols_hc1(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """MCO con errores estándar robustos HC1 y R^2."""
    n, k = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    tss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2)) / tss if tss > 0 else np.nan
    xtx_inv = np.linalg.inv(X.T @ X)
    meat = (X * (resid ** 2)[:, None]).T @ X
    vcov = (n / max(n - k, 1)) * (xtx_inv @ meat @ xtx_inv)
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
    return beta, se, r2


def fwl_residual(v: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Residuo de proyectar v sobre Z (incluye constante)."""
    b, *_ = np.linalg.lstsq(Z, v, rcond=None)
    return v - Z @ b


def bloque_convergencia() -> dict:
    """Convergencia incondicional y condicional en PWT 11.0 (1970-2019 y 1995-2019)."""
    pwt = pd.read_csv(DATA / "t01_pwt110.csv.gz")
    resultados = {}
    for y0, y1 in [(1970, 2019), (1995, 2019)]:
        span = y1 - y0
        sub = pwt[(pwt["year"] >= y0) & (pwt["year"] <= y1)].copy()
        d0 = sub[sub["year"] == y0].set_index("code")
        d1 = sub[sub["year"] == y1].set_index("code")
        means = sub.groupby("code")[["csh_i", "hc"]].mean()
        common = d0.index.intersection(d1.index).intersection(means.index)
        rows = []
        for c in sorted(common):
            r0, r1, m = d0.loc[c], d1.loc[c], means.loc[c]
            vals = [
                r0["rgdpe"], r0["rgdpna"], r0["pop"],
                r1["rgdpna"], r1["pop"], m["csh_i"], m["hc"],
            ]
            if any(not np.isfinite(v) or v <= 0 for v in vals):
                continue
            ypc0_ppp = float(r0["rgdpe"] / r0["pop"])
            g_ypc = 100.0 * np.log((r1["rgdpna"] / r1["pop"]) / (r0["rgdpna"] / r0["pop"])) / span
            g_pop = 100.0 * np.log(r1["pop"] / r0["pop"]) / span
            rows.append({
                "code": c,
                "country": str(r1["country"]),
                "ypc0_ppp": ypc0_ppp,
                "ln_ypc0_ppp": float(np.log(ypc0_ppp)),
                "g_ypc_pct": float(g_ypc),
                "inv_share_pct": float(100.0 * m["csh_i"]),
                "ln_inv_share": float(np.log(m["csh_i"])),
                "hc_mean": float(m["hc"]),
                "ln_hc": float(np.log(m["hc"])),
                "pop_growth_pct": float(g_pop),
            })
        df = pd.DataFrame(rows).set_index("code")
        y = df["g_ypc_pct"].to_numpy()
        X_unc = np.column_stack([np.ones(len(df)), df["ln_ypc0_ppp"].to_numpy()])
        b_u, se_u, r2_u = ols_hc1(y, X_unc)

        Z = np.column_stack([
            np.ones(len(df)),
            df["ln_inv_share"].to_numpy(),
            df["ln_hc"].to_numpy(),
            df["pop_growth_pct"].to_numpy(),
        ])
        X_cond = np.column_stack([
            np.ones(len(df)),
            df["ln_ypc0_ppp"].to_numpy(),
            df["ln_inv_share"].to_numpy(),
            df["ln_hc"].to_numpy(),
            df["pop_growth_pct"].to_numpy(),
        ])
        b_c, se_c, r2_c = ols_hc1(y, X_cond)
        df["fwl_x"] = fwl_residual(df["ln_ypc0_ppp"].to_numpy(), Z)
        df["fwl_y"] = fwl_residual(y, Z)

        tag = f"{y0}_{y1}"
        df.to_csv(OUT_REV / f"convergencia_{tag}.csv")
        resultados[tag] = {
            "n": int(len(df)),
            "y0": y0,
            "y1": y1,
            "uncond": {
                "alpha": float(b_u[0]), "se_alpha": float(se_u[0]),
                "beta": float(b_u[1]), "se_beta": float(se_u[1]),
                "t_beta": float(b_u[1] / se_u[1]), "r2": float(r2_u),
            },
            "cond": {
                "alpha": float(b_c[0]), "se_alpha": float(se_c[0]),
                "beta_y0": float(b_c[1]), "se_beta_y0": float(se_c[1]),
                "t_beta_y0": float(b_c[1] / se_c[1]),
                "beta_ln_sk": float(b_c[2]), "se_ln_sk": float(se_c[2]),
                "beta_ln_hc": float(b_c[3]), "se_ln_hc": float(se_c[3]),
                "beta_pop": float(b_c[4]), "se_pop": float(se_c[4]),
                "r2": float(r2_c),
            },
            "points": registros(df),
        }
        print(
            f"[convergencia {tag}] N={len(df)} | "
            f"incond beta={b_u[1]:+.3f} (se={se_u[1]:.3f}, R2={r2_u:.3f}) | "
            f"cond beta={b_c[1]:+.3f} (se={se_c[1]:.3f}, R2={r2_c:.3f})"
        )
    return resultados


def bloque_kaldor_cy(output_dir: Path = OUT_REV) -> dict:
    """Razones C/Y e I/Y promedio y crecimiento geométrico anual con ajuste de duraderos."""
    a = pd.read_csv(DATA / "t01_annual.csv.gz", parse_dates=["date"])
    vars_need = [
        "gdp", "gdp_defl", "cons_hh", "cons_dur", "cons_dur_defl",
        "inv", "cons_gov", "population", "gdp_real", "exports", "imports",
    ]
    sub = a[a["variable"].isin(vars_need)].copy()
    sub["year"] = sub["date"].dt.year
    delta_d = 0.21
    r_net = 0.04

    rows = []
    for c, grp in sub.groupby("code"):
        piv = grp.pivot_table(index="year", columns="variable", values="value").sort_index()
        req = ["gdp", "cons_hh", "cons_dur", "cons_dur_defl", "inv"]
        if not set(req).issubset(piv.columns):
            continue
        valid = piv[req].dropna()
        valid = valid[(valid > 0).all(axis=1)]
        if len(valid) < 20:
            continue
        # Exigir serie anual contigua
        years = valid.index.to_numpy()
        breaks = np.where(np.diff(years) != 1)[0]
        if len(breaks) > 0:
            segs = np.split(years, breaks + 1)
            best = max(segs, key=len)
            valid = valid.loc[best]
        if len(valid) < 20:
            continue

        # Inventario perpetuo real del acervo de duraderos sobre toda la historia disponible
        cd_real = 100.0 * valid["cons_dur"] / valid["cons_dur_defl"]
        if "gdp_defl" in piv.columns and piv.loc[valid.index, "gdp_defl"].notna().all():
            y_vol = 100.0 * valid["gdp"] / piv.loc[valid.index, "gdp_defl"]
            g_y = float(np.log(y_vol.iloc[-1] / y_vol.iloc[0]) / max(len(valid) - 1, 1))
        else:
            g_y = float(np.log(cd_real.iloc[-1] / cd_real.iloc[0]) / max(len(valid) - 1, 1))
        g_y = max(g_y, 0.0)

        cd0 = float(cd_real.iloc[:3].mean())
        kd_prev = cd0 / (g_y + delta_d)
        sd_nom = []
        for yr, row in valid.iterrows():
            p_d = float(row["cons_dur_defl"]) / 100.0
            sd_nom.append((r_net + delta_d) * p_d * kd_prev)
            kd_prev = (1.0 - delta_d) * kd_prev + float(cd_real.loc[yr])
        valid = valid.copy()
        valid["sd_nom"] = sd_nom
        # Economía ajustada: C* = (C_h - C_d) + S_d, I* = I + C_d, Y* = PIB + S_d
        valid["c_star"] = valid["cons_hh"] - valid["cons_dur"] + valid["sd_nom"]
        valid["i_star"] = valid["inv"] + valid["cons_dur"]
        valid["y_star"] = valid["gdp"] + valid["sd_nom"]
        valid["cy_star_pct"] = 100.0 * valid["c_star"] / valid["y_star"]
        valid["cy_pub_pct"] = 100.0 * valid["cons_hh"] / valid["gdp"]
        valid["iy_star_pct"] = 100.0 * valid["i_star"] / valid["y_star"]
        valid["iy_pub_pct"] = 100.0 * valid["inv"] / valid["gdp"]

        # Ventana de referencia 1995-2019 (o el tramo común disponible dentro de 1995-2024 >= 18 años)
        win = valid.loc[(valid.index >= 1995) & (valid.index <= 2019)]
        if len(win) < 18:
            win = valid.loc[(valid.index >= 1995) & (valid.index <= 2024)]
        if len(win) < 18:
            continue
        # Convención de economía cerrada: repartir X-M entre consumo y FBCF
        # según su peso anual tras reclasificar duraderos. G e inventarios se conservan.
        comercio = piv.reindex(index=win.index, columns=["exports", "imports"])
        cy_con_saldo = np.nan
        iy_con_saldo = np.nan
        if comercio.notna().all().all():
            xn = comercio["exports"] - comercio["imports"]
            peso_c = win["c_star"] / (win["c_star"] + win["i_star"])
            c_imputado = win["c_star"] + peso_c * xn
            i_imputada = win["i_star"] + (1 - peso_c) * xn
            np.testing.assert_allclose(c_imputado + i_imputada, win["c_star"] + win["i_star"] + xn)
            cy_con_saldo = (100 * c_imputado / win["y_star"]).mean()
            iy_con_saldo = (100 * i_imputada / win["y_star"]).mean()
        span = int(win.index[-1] - win.index[0])
        g_cy_star = 100.0 * float(np.log(win["cy_star_pct"].iloc[-1] / win["cy_star_pct"].iloc[0])) / span
        g_cy_pub = 100.0 * float(np.log(win["cy_pub_pct"].iloc[-1] / win["cy_pub_pct"].iloc[0])) / span
        g_iy_star = 100.0 * float(np.log(win["iy_star_pct"].iloc[-1] / win["iy_star_pct"].iloc[0])) / span

        g_ypc = np.nan
        if {"gdp_real", "population"}.issubset(piv.columns):
            sub_y = piv.loc[win.index, ["gdp_real", "population"]].dropna()
            if len(sub_y) >= 18 and (sub_y > 0).all().all():
                sp_y = int(sub_y.index[-1] - sub_y.index[0])
                g_ypc = 100.0 * float(
                    np.log((sub_y["gdp_real"].iloc[-1] / sub_y["population"].iloc[-1])
                           / (sub_y["gdp_real"].iloc[0] / sub_y["population"].iloc[0]))
                ) / sp_y

        rows.append({
            "code": c,
            "start": int(win.index[0]),
            "end": int(win.index[-1]),
            "n_years": int(len(win)),
            "cy_star_mean": float(win["cy_star_pct"].mean()),
            "cy_con_saldo": float(cy_con_saldo),
            "iy_con_saldo": float(iy_con_saldo),
            "cy_pub_mean": float(win["cy_pub_pct"].mean()),
            "sd_share_cstar": float(100.0 * (win["sd_nom"] / win["c_star"]).mean()),
            "g_cy_star_pct": g_cy_star,
            "g_cy_pub_pct": g_cy_pub,
            "iy_star_mean": float(win["iy_star_pct"].mean()),
            "iy_pub_mean": float(win["iy_pub_pct"].mean()),
            "g_iy_star_pct": g_iy_star,
            "g_ypc_pct": float(g_ypc) if np.isfinite(g_ypc) else None,
        })

    df = pd.DataFrame(rows).set_index("code").sort_values("cy_star_mean", ascending=False)
    df.to_csv(output_dir / "kaldor_cy_duraderos.csv")
    print(
        f"[kaldor C*/Y*] N={len(df)} países | mediana C*/Y*={df['cy_star_mean'].median():.1f}% "
        f"(pub {df['cy_pub_mean'].median():.1f}%) | mediana g(C*/Y*)={df['g_cy_star_pct'].median():+.2f}%/año"
    )
    return {
        "n": int(len(df)),
        "median_cy_star": float(df["cy_star_mean"].median()),
        "median_cy_pub": float(df["cy_pub_mean"].median()),
        "median_g_cy_star": float(df["g_cy_star_pct"].median()),
        "countries": registros(df),
    }


def bloque_precios_equipo_fx() -> dict:
    """Cambio acumulado internacional de P_eq / P_C* y corrección por tipo de cambio."""
    q = pd.read_csv(DATA / "t01_quarterly.csv.gz", parse_dates=["date"])
    fx_q = pd.read_csv(DATA / "oecd_fx_lcu_usd_q.csv", parse_dates=["date"])
    vars_q = [
        "inv_equip_defl", "inv_struct_defl", "cons_hh_defl",
        "cons_nondur", "cons_nondur_defl", "cons_semidur", "cons_semidur_defl",
        "cons_serv", "cons_serv_defl", "fx_usd", "neer",
    ]
    sub = q[q["variable"].isin(vars_q)]
    fx_map = fx_q.set_index(["code", "date"])["e"]

    rows = []
    for c, grp in sub.groupby("code"):
        piv = grp.pivot_table(index="date", columns="variable", values="value").sort_index()
        if not {"inv_equip_defl", "cons_hh_defl"}.issubset(piv.columns):
            continue
        # Construir P_{C*} (sin duraderos) donde exista, si no P_C de hogares
        xdur = [k for k in ["cons_nondur", "cons_semidur", "cons_serv"]
                if k in piv.columns and (k + "_defl") in piv.columns]
        p_cstar = None
        if len(xdur) >= 2:
            nom = piv[xdur]
            precios = piv[[k + "_defl" for k in xdur]].set_axis(xdur, axis=1)
            ok = nom.gt(0).all(axis=1) & precios.gt(0).all(axis=1)
            if ok.sum() >= 40:
                # Índice de precios de Törnqvist. Sólo intervienen cambios de
                # precios y cuotas corrientes, invariantes al año base de cada componente.
                gasto, precios = nom.loc[ok], precios.loc[ok]
                cuotas = gasto.div(gasto.sum(axis=1), axis=0)
                peso = (cuotas + cuotas.shift(1)) / 2
                cambio = (peso * np.log(precios).diff()).sum(axis=1, min_count=len(xdur))
                cambio.iloc[0] = 0.0
                p_cstar = 100.0 * np.exp(cambio.cumsum())
        den = p_cstar if p_cstar is not None else piv["cons_hh_defl"]
        den_tipo = "C_nd_serv" if p_cstar is not None else "C_hh"

        # Serie cambiaria: preferimos moneda local por USD (para medir traspaso de equipo importado);
        # para EUA (moneda ancla mundial del equipo) el traspaso bilateral USD es 0 por definición,
        # y contrastamos también frente a NEER cuando aplica.
        if c in fx_map.index.get_level_values(0):
            e_ser = fx_map.loc[c]
        elif "fx_usd" in piv.columns:
            e_ser = piv["fx_usd"]
        elif c == "USA":
            e_ser = pd.Series(1.0, index=piv.index)
        else:
            continue

        df_c = pd.DataFrame({
            "pe": piv["inv_equip_defl"],
            "pc": den,
            "ps": piv["inv_struct_defl"] if "inv_struct_defl" in piv.columns else np.nan,
            "e": e_ser,
        }).loc["1995-01-01":"2019-10-01"]

        core = df_c[["pe", "pc", "e"]].dropna()
        core = core[(core > 0).all(axis=1)]
        if len(core) < 40:
            continue
        # Tramo contiguo trimestral
        diffs_m = (core.index.to_series().dt.to_period("Q").apply(lambda p: p.ordinal)).diff().fillna(1)
        if (diffs_m != 1).any():
            grp_id = (diffs_m != 1).cumsum()
            best_g = grp_id.value_counts().idxmax()
            core = core[grp_id == best_g]
        if len(core) < 40:
            continue

        d_rel_eq = np.log(core["pe"] / core["pc"]).diff().dropna()
        d_e = np.log(core["e"]).diff().dropna()
        idx_d = d_rel_eq.index.intersection(d_e.index)
        d_rel_eq, d_e = d_rel_eq.loc[idx_d], d_e.loc[idx_d]
        T_q = len(d_rel_eq)
        years = T_q / 4.0

        cum_log_raw = 100.0 * float(d_rel_eq.sum())
        cum_pct_raw = 100.0 * (float(np.exp(d_rel_eq.sum())) - 1.0)
        cum_fx_log = 100.0 * float(d_e.sum())

        if c == "USA" or float(100.0 * d_e.std()) < 0.4:
            beta_fx = 0.0
            corr_fx = 0.0
            cum_log_clean = cum_log_raw
        else:
            X = np.column_stack([np.ones(T_q), d_e.to_numpy()])
            b, *_ = np.linalg.lstsq(X, d_rel_eq.to_numpy(), rcond=None)
            beta_fx = float(b[1])
            corr_fx = float(d_rel_eq.corr(d_e))
            # Tendencia tecnológica acumulada a tipo de cambio constante (T_q * mu_hat)
            cum_log_clean = 100.0 * float(T_q * b[0])

        cum_pct_clean = 100.0 * (float(np.exp(cum_log_clean / 100.0)) - 1.0)

        # Placebo de construcción (no transable)
        cum_log_st = np.nan
        corr_st_fx = np.nan
        st_sub = df_c.loc[core.index, ["ps", "pc", "e"]].dropna()
        st_sub = st_sub[(st_sub > 0).all(axis=1)]
        if len(st_sub) >= 40:
            d_st = np.log(st_sub["ps"] / st_sub["pc"]).diff().dropna()
            d_e_st = np.log(st_sub["e"]).diff().reindex(d_st.index).dropna()
            cum_log_st = 100.0 * float(d_st.sum())
            if float(100.0 * d_e_st.std()) >= 0.4:
                corr_st_fx = float(d_st.loc[d_e_st.index].corr(d_e_st))

        rows.append({
            "code": c,
            "den_tipo": den_tipo,
            "start": str(core.index[0].to_period("Q")),
            "end": str(core.index[-1].to_period("Q")),
            "n_q": int(T_q),
            "years": round(years, 2),
            "cum_log_raw": cum_log_raw,
            "cum_pct_raw": cum_pct_raw,
            "ann_log_raw": cum_log_raw / years,
            "beta_fx": beta_fx,
            "corr_eq_fx": corr_fx,
            "cum_fx_log": cum_fx_log,
            "cum_log_clean": cum_log_clean,
            "cum_pct_clean": cum_pct_clean,
            "ann_log_clean": cum_log_clean / years,
            "cum_log_struct": float(cum_log_st) if np.isfinite(cum_log_st) else None,
            "corr_struct_fx": float(corr_st_fx) if np.isfinite(corr_st_fx) else None,
        })

    df = pd.DataFrame(rows).set_index("code").sort_values("cum_log_clean")
    df.to_csv(OUT_REV / "precios_equipo_fx.csv")
    n_fall_raw = int((df["cum_log_raw"] < 0).sum())
    n_fall_clean = int((df["cum_log_clean"] < 0).sum())
    print(
        f"[precios equipo FX] N={len(df)} países | cae en {n_fall_raw}/{len(df)} crudo y "
        f"{n_fall_clean}/{len(df)} limpio de FX | mediana acum log: crudo={df['cum_log_raw'].median():.1f}, "
        f"limpio={df['cum_log_clean'].median():.1f}, estructuras={df['cum_log_struct'].dropna().median():+.1f}"
    )
    return {
        "n": int(len(df)),
        "n_fall_raw": n_fall_raw,
        "n_fall_clean": n_fall_clean,
        "median_cum_log_raw": float(df["cum_log_raw"].median()),
        "median_cum_log_clean": float(df["cum_log_clean"].median()),
        "median_cum_pct_clean": float(df["cum_pct_clean"].median()),
        "median_cum_log_struct": float(df["cum_log_struct"].dropna().median()),
        "countries": registros(df),
    }


def bloque_trabajo_anual() -> dict:
    """Mercado laboral con datos anuales: horas por ocupado (precedencia CN), tasa de empleo e informalidad."""
    pwt = pd.read_csv(DATA / "t01_pwt110.csv.gz")
    a = pd.read_csv(DATA / "t01_annual.csv.gz", parse_dates=["date"])
    a["year"] = a["date"].dt.year

    # Horas anuales por persona ocupada en Cuentas Nacionales (OCDE/Eurostat: miles h * 1000 / miles pers.)
    na_all = a[a["variable"].isin(["hours", "emp"])].pivot_table(
        index=["code", "year"], columns="variable", values="value"
    )
    na_all["avh_na"] = 1000.0 * na_all["hours"] / na_all["emp"]
    na19 = na_all.xs(2019, level="year")["avh_na"].dropna()

    # Corte transversal pre-COVID 2019
    p19 = pwt[pwt["year"] == 2019].set_index("code").copy()
    p19["ypc_ppp"] = p19["rgdpe"] / p19["pop"]
    p19["emp_pop_pct"] = 100.0 * p19["emp"] / p19["pop"]
    p19["avh_best"] = na19.combine_first(p19["avh"])
    p19["avh_source"] = np.where(p19.index.isin(na19.index), "CN", "PWT")

    cross_avh = p19.dropna(subset=["avh_best", "ypc_ppp", "emp_pop_pct"]).copy()
    cross_avh["ln_ypc_ppp"] = np.log(cross_avh["ypc_ppp"])

    lab_vars = a[(a["year"].between(2017, 2019)) & (a["variable"].isin(["epop", "selfemp_share", "informal_rate", "hours_week_lfs"]))]
    lab_piv = lab_vars.sort_values("year").groupby(["code", "variable"])["value"].last().unstack("variable")
    cross = cross_avh[
        ["country", "ypc_ppp", "ln_ypc_ppp", "avh_best", "avh", "avh_source", "emp_pop_pct"]
    ].rename(columns={"avh": "avh_pwt", "avh_best": "avh"}).join(lab_piv, how="left")

    sub_cn = cross[cross["avh_source"] == "CN"]
    b_cn, se_cn, r2_cn = ols_hc1(
        sub_cn["avh"].to_numpy(),
        np.column_stack([np.ones(len(sub_cn)), sub_cn["ln_ypc_ppp"].to_numpy()]),
    )
    b_all, se_all, r2_all = ols_hc1(
        cross["avh"].to_numpy(),
        np.column_stack([np.ones(len(cross)), cross["ln_ypc_ppp"].to_numpy()]),
    )
    cross.to_csv(OUT_REV / "trabajo_anual_2019.csv")

    # Trayectorias seculares 1970-2023 (CN donde exista serie larga; si empieza en 1995 como MEX, CN desde 1995)
    traj = {}
    for cc in ["USA", "DEU", "FRA", "KOR", "JPN", "MEX", "ESP", "GBR"]:
        s_pwt = pwt[(pwt["code"] == cc) & (pwt["year"] >= 1970)].set_index("year").sort_index()
        s_na = na_all.loc[cc, "avh_na"].dropna() if cc in na_all.index.get_level_values(0) else pd.Series(dtype=float)
        if cc == "MEX":
            # En México PWT divide entre puestos (~70M) y CN entre ocupados (~54M); usamos CN homogénea
            avh_s = s_na.loc[s_na.index >= 1993]
        elif len(s_na) >= 25:
            # Empalmar hacia atrás antes del inicio de CN sólo si la razón en el solape es ~1 (misma definición)
            overlap = s_na.index.intersection(s_pwt["avh"].dropna().index)
            if len(overlap) > 0 and abs(float((s_na.loc[overlap[0]] / s_pwt.loc[overlap[0], "avh"]) - 1.0)) < 0.06:
                ratio0 = float(s_na.loc[overlap[0]] / s_pwt.loc[overlap[0], "avh"])
                pre = (s_pwt.loc[s_pwt.index < overlap[0], "avh"] * ratio0).dropna()
                avh_s = pd.concat([pre, s_na]).sort_index()
            else:
                avh_s = s_na
        else:
            avh_s = s_pwt["avh"].dropna()
        ep_s = (100.0 * s_pwt["emp"] / s_pwt["pop"]).dropna()
        traj[cc] = {
            "year_avh": [int(y) for y in avh_s.index],
            "avh": avh_s.round(1).tolist(),
            "year_ep": [int(y) for y in ep_s.index],
            "emp_pop_pct": ep_s.round(2).tolist(),
        }

    print(
        f"[trabajo anual] N_CN={len(sub_cn)} (pendiente={b_cn[1]:+.1f}, se={se_cn[1]:.1f}, R2={r2_cn:.3f}) | "
        f"N_total={len(cross)} (pendiente={b_all[1]:+.1f})"
    )
    return {
        "n_cn": int(len(sub_cn)),
        "slope_cn": float(b_cn[1]),
        "se_slope_cn": float(se_cn[1]),
        "intercept_cn": float(b_cn[0]),
        "r2_cn": float(r2_cn),
        "n_2019": int(len(cross)),
        "slope_all": float(b_all[1]),
        "se_slope_all": float(se_all[1]),
        "cross_2019": registros(cross),
        "trajectories": traj,
    }


def _desestacionalizar_trimestral(s: pd.Series) -> pd.Series:
    """Si las diferencias logarítmicas muestran estacionalidad residual (F >= 10), purga medias trimestrales."""
    dl = np.log(s).diff().dropna()
    if len(dl) < 20:
        return s
    qtr = dl.index.quarter
    overall = dl.mean()
    means = dl.groupby(qtr).transform("mean")
    ss_between = float(((means - overall) ** 2).sum())
    ss_within = float(((dl - means) ** 2).sum())
    df1, df2 = 3, len(dl) - 4
    f_stat = (ss_between / df1) / (ss_within / max(df2, 1)) if ss_within > 0 else 0.0
    if f_stat < 10.0:
        return s
    dl_adj = dl - (means - overall)
    log_adj = np.log(s.iloc[0]) + np.r_[0.0, dl_adj.cumsum().to_numpy()]
    return pd.Series(np.exp(log_adj), index=s.index)


def _indice_tornqvist_vol(noms: dict[str, pd.Series], vols: dict[str, pd.Series]) -> pd.Series:
    """Índice de cantidad encadenado Törnqvist sobre pesos nominales y volúmenes reales."""
    nom_df = pd.DataFrame(noms).dropna()
    vol_df = pd.DataFrame(vols).reindex(nom_df.index).dropna()
    idx = nom_df.index.intersection(vol_df.index)
    nom_df, vol_df = nom_df.loc[idx], vol_df.loc[idx]
    shares = nom_df.div(nom_df.sum(axis=1), axis=0)
    w_bar = 0.5 * (shares + shares.shift(1))
    dlog_q = (w_bar * np.log(vol_df).diff()).sum(axis=1)
    dlog_q.iloc[0] = 0.0
    return np.exp(dlog_q.cumsum())


def bloque_consumo_duraderos_rbc() -> dict:
    """Volatilidad relativa sigma(c)/sigma(y) bajo 3 definiciones del consumo frente a modelos RBC."""
    q = pd.read_csv(DATA / "t01_quarterly.csv.gz", parse_dates=["date"])
    vars_q = [
        "gdp", "gdp_defl", "cons_hh", "cons_hh_defl",
        "cons_dur", "cons_dur_defl", "cons_nondur", "cons_nondur_defl",
        "cons_semidur", "cons_semidur_defl", "cons_serv", "cons_serv_defl",
    ]
    sub = q.loc[q["variable"].isin(vars_q) & (q.date < "2020-01-01")]
    horas = q.loc[q.variable.eq("hours")].pivot(index="date", columns="code", values="value")
    usa = pd.read_csv(DATA / "HOANBS.csv", index_col=0, parse_dates=True)
    horas["USA"] = usa["HOANBS"]
    delta_dq = 1.0 - (1.0 - 0.21) ** 0.25
    r_q = (1.0 + 0.04) ** 0.25 - 1.0

    rows = []
    for c, grp in sub.groupby("code"):
        piv = grp.pivot_table(index="date", columns="variable", values="value").sort_index()
        req = ["gdp", "gdp_defl", "cons_hh", "cons_hh_defl", "cons_dur", "cons_dur_defl"]
        xdur = [k for k in ["cons_nondur", "cons_semidur", "cons_serv"]
                if k in piv.columns and (k + "_defl") in piv.columns]
        if not set(req).issubset(piv.columns) or len(xdur) < 2:
            continue
        cols_all = req + xdur + [k + "_defl" for k in xdur]
        valid = piv[cols_all].dropna()
        valid = valid[(valid > 0).all(axis=1)]
        if len(valid) < 48:
            continue
        # Tramo contiguo trimestral
        ord_q = valid.index.to_series().dt.to_period("Q").apply(lambda p: p.ordinal)
        brk = ord_q.diff().fillna(1) != 1
        if brk.any():
            gid = brk.cumsum()
            valid = valid[gid == gid.value_counts().idxmax()]
        if len(valid) < 48:
            continue

        # Volúmenes reales desestacionalizados (cociente nominal / deflactor primero)
        y_real_full = _desestacionalizar_trimestral(100.0 * valid["gdp"] / valid["gdp_defl"])
        c_tot_real = _desestacionalizar_trimestral(100.0 * valid["cons_hh"] / valid["cons_hh_defl"])
        cd_real = _desestacionalizar_trimestral(100.0 * valid["cons_dur"] / valid["cons_dur_defl"])
        vols_nds = {k: _desestacionalizar_trimestral(100.0 * valid[k] / valid[k + "_defl"]) for k in xdur}
        noms_nds = {k: _desestacionalizar_trimestral(valid[k]) for k in xdur}
        gdp_nom_sa = _desestacionalizar_trimestral(valid["gdp"])

        # Inventario perpetuo anclado en participación media de senda balanceada
        g_yq = max(float(np.expm1(np.log(y_real_full.iloc[-1] / y_real_full.iloc[0]) / (len(valid) - 1))), 0.0)
        cd0_bgp = float((cd_real / y_real_full).mean() * y_real_full.iloc[0])
        kd_prev = cd0_bgp / (g_yq + delta_dq)
        kd_lag, sd_nom = [], []
        for dt, r_row in valid.iterrows():
            kd_lag.append(kd_prev)
            p_d = float(r_row["cons_dur_defl"]) / 100.0
            sd_nom.append((r_q + delta_dq) * p_d * kd_prev)
            kd_prev = (1.0 - delta_dq) * kd_prev + float(cd_real.loc[dt])
        kd_ser = pd.Series(kd_lag, index=valid.index)
        sd_ser = pd.Series(sd_nom, index=valid.index)

        c_nds_real = _indice_tornqvist_vol(noms_nds, vols_nds)
        c_star_real = _indice_tornqvist_vol({**noms_nds, "sd": sd_ser}, {**vols_nds, "sd": kd_ser})
        y_star_real = _indice_tornqvist_vol({"gdp": gdp_nom_sa, "sd": sd_ser}, {"gdp": y_real_full, "sd": kd_ser})

        # Evaluar en ventana pre-COVID 1995Q1-2019Q4 (al menos 48 trimestres comunes)
        w = slice("1995-01-01", "2019-10-01")
        df_w = pd.DataFrame({
            "y_pub": 100.0 * np.log(y_real_full.loc[w]),
            "y_star": 100.0 * np.log(y_star_real.loc[w]),
            "c_tot": 100.0 * np.log(c_tot_real.loc[w]),
            "c_dur": 100.0 * np.log(cd_real.loc[w]),
            "c_nds": 100.0 * np.log(c_nds_real.loc[w]),
            "c_star": 100.0 * np.log(c_star_real.loc[w]),
        }).dropna()
        if len(df_w) < 48:
            continue

        out_row = {
            "code": c,
            "start": str(df_w.index[0].to_period("Q")),
            "end": str(df_w.index[-1].to_period("Q")),
            "n_q": int(len(df_w)),
        }
        for fname, fn in [
            ("hp", lambda s: pd.Series(hp_filter(s, 1600.0)[0], index=s.index)),
            ("ham", lambda s: pd.Series(hamilton_filter(s, 8, 4)[0], index=s.index)),
        ]:
            cy_pub = fn(df_w["y_pub"]).dropna()
            cy_star = fn(df_w["y_star"]).dropna()
            cc_tot = fn(df_w["c_tot"]).reindex(cy_pub.index).dropna()
            cc_nds = fn(df_w["c_nds"]).reindex(cy_pub.index).dropna()
            cc_star = fn(df_w["c_star"]).reindex(cy_pub.index).dropna()
            sy_pub = float(cy_pub.loc[cc_tot.index].std(ddof=1))
            sy_star = float(cy_star.loc[cc_star.index].std(ddof=1))
            out_row[f"sc_dur_{fname}"] = float(fn(df_w["c_dur"]).dropna().std(ddof=1) / sy_pub)
            out_row[f"sc_tot_{fname}"] = float(cc_tot.std(ddof=1) / sy_pub)
            out_row[f"sc_nds_{fname}"] = float(cc_nds.std(ddof=1) / sy_pub)
            out_row[f"sc_star_{fname}"] = float(cc_star.std(ddof=1) / sy_pub)
            out_row[f"sc_star_ystar_{fname}"] = float(cc_star.std(ddof=1) / sy_star)
        if c in horas:
            h = horas[c].reindex(df_w.index).dropna()
            if len(h) >= 48 and (h > 0).all() and np.all(np.diff(h.index.to_period("Q").asi8) == 1):
                h = _desestacionalizar_trimestral(h)
                h_ciclo = hp_filter(100 * np.log(h), 1600)[0]
                y_ciclo = hp_filter(df_w.loc[h.index, "y_pub"], 1600)[0]
                out_row.update(n_h=len(h), inicio_h=str(h.index[0].to_period("Q")),
                               fin_h=str(h.index[-1].to_period("Q")),
                               sh_hp=float(np.std(h_ciclo, ddof=1) / np.std(y_ciclo, ddof=1)),
                               rho_hy_hp=float(np.corrcoef(h_ciclo, y_ciclo)[0, 1]))
        rows.append(out_row)

    df = pd.DataFrame(rows).set_index("code").sort_values("sc_tot_hp", ascending=False)
    df.to_csv(OUT_REV / "consumo_volatilidad_duraderos.csv")

    rbc_raw = json.loads((DATA / "a4_rbc_momentos_extensiones.json").read_text())["rbc_modelos"]
    rbc_bench = {}
    for key, label, row in [("rbc_canonico_div", "RBC divisible", "rbc_div_nu4"),
                            ("rbc_indivisible", "RBC loterías", "rbc_hr_loterias"),
                            ("rbc_multichoque", "RBC real multichoque", "rbc_multichoque")]:
        m = rbc_raw[row]["hp1600"]
        rbc_bench[key] = dict(label=label, hp=m["sc_sy"], ham=rbc_raw[row]["hamilton"]["sc_sy"],
                              sh_hp=m["sl_sy"], rho_hy_hp=m["corr_ly"])

    # Momentos HP de las tres especificaciones monetarias, con el operador de
    # ventana finita y la calibración de scripts/ciclo_monetario_a4.py.
    tabla_monetaria = ROOT / "reviews/2026-11-29-slides04-tarde/momentos_datos_y_modelos.csv"
    if not tabla_monetaria.exists():
        tabla_monetaria = ROOT / "outputs/slides4/momentos_datos_y_modelos.csv"
    monetary = pd.read_csv(tabla_monetaria, index_col="economia")
    for label in ("MIU", "CIA C", "CIA C+I"):
        m = monetary.loc[label]
        rbc_bench[label] = dict(label=label, hp=m["sd_c/sd_y"], sh_hp=m["sd_l/sd_y"],
                                rho_hy_hp=m["corr_ly"])

    from puremacro.dsge import load_mod
    from scripts.momentos_tendencia_b1 import momentos_niveles
    soe = load_mod(ROOT / "modelos/b1_soe_completo.mod")
    cov = soe.theoretical_moments(hp_filter=1600, lags=0).covariance
    def sd_relativa(x):
        return float(np.sqrt(cov.loc[x, x] / cov.loc["y", "y"]) * soe.steady_state.y / soe.steady_state[x])
    rbc_bench["soe_completo"] = dict(label="SOE multichoque", hp=sd_relativa("c"), sh_hp=sd_relativa("l"),
        rho_hy_hp=float(cov.loc["l", "y"] / np.sqrt(cov.loc["l", "l"] * cov.loc["y", "y"])))
    tendencia = load_mod(ROOT / "modelos/b1_soe_ag.mod")
    ag = momentos_niveles(tendencia, {"e_z": .004, "e_g": .006})
    rbc_bench["soe_ag_tendencia"] = dict(label="SOE con tendencia emergente", hp=ag["sigma_c_sobre_y"])
    print(
        f"[volatilidad consumo duraderos] N={len(df)} países | mediana HP: "
        f"C_total={df['sc_tot_hp'].median():.2f} -> C_ND+S={df['sc_nds_hp'].median():.2f} "
        f"-> C*_imputado={df['sc_star_hp'].median():.2f} | "
        f"USA HP: {df.loc['USA', 'sc_tot_hp']:.2f} -> {df.loc['USA', 'sc_nds_hp']:.2f} -> {df.loc['USA', 'sc_star_hp']:.2f} | "
        f"MEX HP: {df.loc['MEX', 'sc_tot_hp']:.2f} -> {df.loc['MEX', 'sc_nds_hp']:.2f} -> {df.loc['MEX', 'sc_star_hp']:.2f}"
    )
    return {
        "n": int(len(df)),
        "medians_hp": {
            "c_tot": float(df["sc_tot_hp"].median()),
            "c_nds": float(df["sc_nds_hp"].median()),
            "c_star": float(df["sc_star_hp"].median()),
        },
        "medians_ham": {
            "c_tot": float(df["sc_tot_ham"].median()),
            "c_nds": float(df["sc_nds_ham"].median()),
            "c_star": float(df["sc_star_ham"].median()),
        },
        "n_drop_hp": int((df["sc_star_hp"] < df["sc_tot_hp"]).sum()),
        "rbc_benchmarks": rbc_bench,
        "countries": registros(df),
    }


def bloque_fisco_y_deuda() -> dict:
    """Composición fiscal en cuentas nacionales y deuda pública BIS."""
    a = pd.read_csv(DATA / "t01_annual.csv.gz", parse_dates=["date"])
    q = pd.read_csv(DATA / "t01_quarterly.csv.gz", parse_dates=["date"])
    a["year"] = a["date"].dt.year

    fvars = ["gdp", "cons_gov", "inv_gov", "taxes_prod_imp", "vat", "subsidies"]
    sub = a[(a["year"].between(2015, 2019)) & (a["variable"].isin(fvars))]
    piv = sub.pivot_table(index=["code", "year"], columns="variable", values="value")
    # Deuda pública BIS (promedio 2015-2019 y último dato 2025/2026)
    dq = q[q["variable"] == "credit_gov_gdp"].copy()
    dq["year"] = dq["date"].dt.year
    d_1519 = dq[dq["year"].between(2015, 2019)].groupby("code")["value"].mean()
    d_last = dq.sort_values("date").groupby("code")["value"].last()
    d_2007 = dq[dq["year"] == 2007].groupby("code")["value"].mean()

    paises_foco = ["FRA", "DEU", "ESP", "GBR", "USA", "JPN", "KOR", "CHL", "BRA", "MEX", "COL"]
    rows = []
    for c in paises_foco:
         row = {"code": c}
         if c in piv.index.get_level_values(0):
             g = piv.loc[c]
             if "gdp" in g.columns and g["gdp"].notna().any():
                 for col, outk in [
                     ("cons_gov", "cg_gdp"),
                     ("inv_gov", "ig_gdp"),
                     ("taxes_prod_imp", "tax_ind_gdp"),
                     ("subsidies", "sub_gdp"),
                 ]:
                     if col in g.columns and g[col].notna().any():
                         row[outk] = float(100.0 * (g[col] / g["gdp"]).dropna().mean())
                     else:
                         row[outk] = None
         row["debt_2007"] = float(d_2007[c]) if c in d_2007.index else None
         row["debt_2015_19"] = float(d_1519[c]) if c in d_1519.index else None
         row["debt_latest"] = float(d_last[c]) if c in d_last.index else None
         rows.append(row)

    df_fisc = pd.DataFrame(rows).set_index("code")
    df_fisc.to_csv(OUT_REV / "fisco_deuda_paises.csv")

    # Trayectorias trimestrales de deuda BIS para gráfico secular
    debt_traj = {}
    for cc in ["USA", "JPN", "DEU", "GBR", "ESP", "MEX"]:
        s = dq[dq["code"] == cc].sort_values("date")
        debt_traj[cc] = {
            "date": s["date"].dt.strftime("%Y-%m-%d").tolist(),
            "value": s["value"].round(2).tolist(),
        }

    # EUA federal (tax14_us_fiscal.csv): ingresos tributarios federales vs gasto federal (% PIB)
    us_f = pd.read_csv(DATA / "tax14_us_fiscal.csv", parse_dates=["date"]).sort_index()
    us_f["tax_gdp"] = 100.0 * us_f["fedtax"] / us_f["gdp"]
    us_f["spend_gdp"] = 100.0 * us_f["fedspend"] / us_f["gdp"]

    print(
        f"[fisco y deuda] N_deuda_BIS={dq['code'].nunique()} áreas | "
        f"Deuda última: JPN={d_last.get('JPN', np.nan):.1f}%, USA={d_last.get('USA', np.nan):.1f}%, "
        f"DEU={d_last.get('DEU', np.nan):.1f}%, MEX={d_last.get('MEX', np.nan):.1f}%"
    )
    return {
        "n_bis_debt": int(dq["code"].nunique()),
        "table_countries": registros(df_fisc),
        "debt_trajectories": debt_traj,
        "us_fed_means": {
            "tax_gdp_mean": float(us_f["tax_gdp"].mean()),
            "spend_gdp_mean": float(us_f["spend_gdp"].mean()),
        },
    }


def bloque_monetario_financiero() -> dict:
    """Hechos estilizados de inflación, tasas de política, crédito y spreads financieros."""
    m = pd.read_csv(DATA / "t01_monthly.csv.gz", parse_dates=["date"])
    q = pd.read_csv(DATA / "t01_quarterly.csv.gz", parse_dates=["date"])
    rates = pd.read_csv(DATA / "t01_blocks" / "m_rates.csv.gz", parse_dates=["date"])
    usrec = pd.read_csv(DATA / "USREC.csv", parse_dates=["observation_date"]).rename(
        columns={"observation_date": "date", "USREC": "rec"}
    )

    # 1. Regímenes de inflación y tasas en 6 economías (2000-2026)
    inf_stats = []
    for cc in ["USA", "MEX", "DEU", "GBR", "BRA", "CHL", "JPN"]:
        piv = (
            m[(m["code"] == cc) & (m["variable"].isin(["cpi", "policy_rate"]))]
            .pivot_table(index="date", columns="variable", values="value")
            .sort_index()
        )
        if "cpi" not in piv.columns:
            continue
        inf = 100.0 * (piv["cpi"] / piv["cpi"].shift(12) - 1.0)
        pr = piv["policy_rate"] if "policy_rate" in piv.columns else pd.Series(dtype=float)
        gm = inf.loc["2001-01-01":"2019-12-31"].dropna()
        surge = inf.loc["2021-01-01":"2023-12-31"].dropna()
        last_inf = inf.dropna().iloc[-1] if len(inf.dropna()) else np.nan
        pr_max = pr.loc["2021-01-01":].dropna().max() if len(pr.loc["2021-01-01":].dropna()) else np.nan
        inf_stats.append({
            "code": cc,
            "inf_mean_2001_19": float(gm.mean()) if len(gm) else None,
            "inf_sd_2001_19": float(gm.std()) if len(gm) else None,
            "inf_peak_2021_23": float(surge.max()) if len(surge) else None,
            "inf_latest": float(last_inf) if np.isfinite(last_inf) else None,
            "policy_peak_2021_26": float(pr_max) if np.isfinite(pr_max) else None,
        })
    pd.DataFrame(inf_stats).to_csv(OUT_REV / "inflacion_regimenes.csv", index=False)

    # 2. Spread corporativo Baa - 10Y y pendiente 10Y - 3M en EUA frente a recesiones NBER
    us_r = (
        rates[rates["code"] == "USA"]
        .pivot_table(index="date", columns="variable", values="value")
        .sort_index()
    )
    us_r["baa_spread"] = us_r["yield_corp_baa"] - us_r["yield_10y"]
    us_r["term_slope"] = us_r["yield_10y"] - us_r["rate_3m"]
    us_r = us_r.join(usrec.set_index("date")["rec"], how="left")
    w_fin = us_r.loc["1970-01-01":].dropna(subset=["baa_spread", "rec"])
    spread_rec = float(w_fin.loc[w_fin["rec"] == 1, "baa_spread"].mean())
    spread_exp = float(w_fin.loc[w_fin["rec"] == 0, "baa_spread"].mean())

    # 3. Prociclicidad del crédito privado real en el ciclo (USA y panel BIS)
    ventana = q[q["date"].between("1995-01-01", "2019-10-01")]
    # El saldo BIS en moneda nacional es de fin de trimestre (sin ajuste
    # estacional). La razón BIS se calcula con cuatro flujos de PIB nominal.
    saldo = ventana.loc[
        ventana["variable"].eq("credit") & ventana["source"].eq("q_bis")
    ].set_index(["code", "date"])["value"].rename("credito")
    # Emparejar PIB nominal desestacionalizado y su propio deflactor.
    cuentas = ventana[ventana["variable"].isin(["gdp", "gdp_defl"])].pivot(
        index=["code", "date", "source"], columns="variable", values="value"
    ).dropna().droplevel("source")
    panel = cuentas.join(saldo, how="inner", validate="one_to_one")
    panel = panel[(panel > 0).all(axis=1)].sort_index()
    cred_corrs = []
    for cc, grp in panel.groupby(level="code"):
        d = grp.droplevel("code")
        trimestres = d.index.to_period("Q").asi8
        tramos = np.r_[0, np.cumsum(np.diff(trimestres) != 1)]
        # El filtro HP requiere una malla regular. Con huecos se conserva el
        # tramo común continuo más largo (el primero en caso de empate).
        d = max((tramo for _, tramo in d.groupby(tramos)), key=len)
        if len(d) < 60:
            continue
        y_real = 100.0 * d["gdp"] / d["gdp_defl"]
        cred_real = 100.0 * d["credito"] / d["gdp_defl"]
        cy = pd.Series(hp_filter(100.0 * np.log(y_real), 1600.0)[0], index=d.index)
        cc_r = pd.Series(hp_filter(100.0 * np.log(cred_real), 1600.0)[0], index=d.index)
        cred_corrs.append({
            "code": cc, "first_quarter": str(d.index[0].to_period("Q")),
            "last_quarter": str(d.index[-1].to_period("Q")), "n": len(d),
            "corr_cred_y_hp": float(cc_r.corr(cy)), "sd_cred_rel": float(cc_r.std() / cy.std()),
        })
    df_cred = pd.DataFrame(cred_corrs)
    df_cred.to_csv(OUT_REV / "credito_ciclico_bis.csv", index=False)

    print(
        f"[monetario/financiero] Spread Baa-10Y EUA: expansión={spread_exp:.2f} pp vs recesión={spread_rec:.2f} pp | "
        f"Crédito real procíclico en {(df_cred['corr_cred_y_hp'] > 0).sum()}/{len(df_cred)} países "
        f"(mediana corr={df_cred['corr_cred_y_hp'].median():+.2f})"
    )
    return {
        "inflation_regimes": inf_stats,
        "us_baa_spread": {
            "expansion_mean": spread_exp,
            "recession_mean": spread_rec,
        },
        "credit_cyclicality": {
            "n_countries": int(len(df_cred)),
            "n_procyclical": int((df_cred["corr_cred_y_hp"] > 0).sum()),
            "median_corr": float(df_cred["corr_cred_y_hp"].median()),
            "median_rel_sd": float(df_cred["sd_cred_rel"].median()),
        },
    }


def main() -> None:
    OUT_REV.mkdir(parents=True, exist_ok=True)
    resumen = {
        "convergencia": bloque_convergencia(),
        "kaldor_cy": bloque_kaldor_cy(),
        "precios_equipo_fx": bloque_precios_equipo_fx(),
        "trabajo_anual": bloque_trabajo_anual(),
        "consumo_duraderos_rbc": bloque_consumo_duraderos_rbc(),
        "fisco_y_deuda": bloque_fisco_y_deuda(),
        "monetario_financiero": bloque_monetario_financiero(),
    }
    out_json = DATA / "a1_hechos_estilizados.json"
    out_json.write_text(json.dumps(resumen, indent=2, ensure_ascii=False, allow_nan=False))
    print(f"\nResumen guardado en {out_json} y CSVs en {OUT_REV}/")


if __name__ == "__main__":
    main()
