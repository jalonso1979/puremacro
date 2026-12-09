"""VIX y EPU no son equivalentes. LP nacionales y FEVD de Fisher con agregados de BEA."""

from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.vector_ar.util import comp_matrix
from scripts.identificacion_a5 import largo_plazo

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "notebooks/data_curso"
OUT = ROOT / (
    "reviews/2026-12-04-ocho-mazos/datos5"
    if (ROOT / "Slides05mav.tex").exists()
    else "outputs/slides5"
)


def proyecciones(trabajo=False):
    epu = pd.read_csv(DATA / "a4_epu_industria_mensual.csv", parse_dates=["mes"])
    qna = pd.read_csv(DATA / "qna_gasto.csv", parse_dates=["date"])
    labor = pd.read_csv(DATA / "qna_mercado_laboral.csv", parse_dates=["date"])
    usa = pd.read_csv(
        DATA / "b1_empleo_horas_bls.csv", index_col="date", parse_dates=True
    )
    usa = (
        usa.resample("QS")
        .mean()
        .rename(columns={"CES0500000006": "emp", "AWHI": "hours"})
    )
    resultados = []
    for pais, base in epu.groupby("pais"):
        q = qna[qna.code.eq(pais)].set_index("date").loc["1996":"2019"]
        idx = base.set_index("mes").epu.resample("QS").mean()
        y = pd.DataFrame(
            {
                "pib": 100 * np.log(q.gdp / q.gdp_defl),
                "inversion": 100 * np.log(q.inv / q.inv_defl),
                "consumo": 100 * np.log(q.cons_hh / q.cons_hh_defl),
            }
        )
        y = y.join(np.log(idx).rename("epu")).asfreq("QS")
        assert len(y) == 96 and y.notna().all().all()
        if trabajo:
            if pais not in ("DEU", "FRA", "MEX", "USA"):
                continue
            lot = usa if pais == "USA" else labor[labor.code.eq(pais)].set_index("date")
            y = y.join(
                (100 * np.log(lot[["emp", "hours"]])).rename(
                    columns={"emp": "empleo", "hours": "horas"}
                )
            ).loc["2005":"2019"]
            assert len(y) == 60 and y.notna().all().all()
        reg = pd.concat(
            [y.epu, y.pib.diff().rename("dy"), y.inversion.diff().rename("di")], axis=1
        )
        lags = pd.concat([reg.shift(i).add_suffix(f"_L{i}") for i in [1, 2]], axis=1)
        muestra = y.index[3:-4]
        X = sm.add_constant(lags.loc[muestra])
        innov = sm.OLS(y.epu.loc[muestra], X).fit().resid
        X = X.assign(sorpresa=innov / innov.std(ddof=1))
        for var in (
            ["empleo", "horas"] if trabajo else ["pib", "consumo", "inversion"]
        ):
            for h in (0, 4):
                dep = (y[var].shift(-h) - y[var].shift(1)).loc[muestra]
                fit = sm.OLS(dep, X).fit(cov_type="HAC", cov_kwds={"maxlags": h + 1})
                lo, hi = fit.conf_int(alpha=0.1).loc["sorpresa"]
                resultados.append(
                    (pais, var, h, len(muestra), fit.params.sorpresa, lo, hi)
                )
    return pd.DataFrame(
        resultados, columns=["pais", "variable", "h", "n", "respuesta", "p05", "p95"]
    )


def varianza(horas="diferencias"):
    """FEVD del bloque de Fisher con agregados. horas="niveles": log-niveles, caso base de Fisher (2006)."""
    assert horas in ("diferencias", "niveles"), horas
    us = pd.read_csv(DATA / "gali1999.csv", index_col="date", parse_dates=True)
    for c in ["PERIC", "GDPC1", "PCECC96", "GPDIC1"]:
        s = pd.read_csv(DATA / f"{c}.csv", index_col=0, parse_dates=True).iloc[:, 0]
        us[c] = s.resample("QS").mean()
    niveles = pd.DataFrame(
        {
            "precio": us.PERIC,
            "productividad": us.ophnfb,
            "horas": us.hoanbs / us.cnp16ov,
            **{
                c: us[serie] / us.cnp16ov
                for c, serie in [
                    ("PIB", "GDPC1"),
                    ("consumo", "PCECC96"),
                    ("inversion", "GPDIC1"),
                ]
            },
        }
    )
    d = (100 * np.log(niveles)).diff().loc["1955":"2007"]
    if horas == "niveles":
        d["horas"] = 100 * np.log(niveles.horas).loc["1955":"2007"]
    assert len(d) == 212 and d.notna().all().all()
    core, B, _ = largo_plazo(d.iloc[:, :3])
    B[:, 0] *= -1
    q = d.to_numpy()
    X = np.column_stack(
        [np.ones(len(q) - 4)]
        + [q[4 - i : len(q) - i] for i in range(1, 5)]
        + [core.resid]
    )
    coef = np.linalg.lstsq(X, q[4:, 3:], rcond=None)[0]
    resto = q[4:, 3:] - X @ coef
    np.testing.assert_allclose(core.resid.T @ resto, 0, atol=1e-8)
    # Same residual covariance normalization as the core. Grouping all three
    # satellite shocks makes their combined share invariant to their order.
    impact = np.zeros((6, 6))
    impact[:3, :3] = B
    impact[3:, :3] = coef[-3:].T @ B
    impact[3:, 3:] = np.linalg.cholesky(resto.T @ resto / core.df_resid)
    A = np.zeros((4, 6, 6))
    A[:, :3, :3] = core.coefs
    A[:, 3:, :] = coef[1:25].reshape(4, 6, 3).transpose(0, 2, 1)
    assert max(abs(np.linalg.eigvals(comp_matrix(A)))) < 1
    ma = [impact]
    for h in range(1, 20):
        ma.append(sum(A[i - 1] @ ma[h - i] for i in range(1, min(h, 4) + 1)))
    accumulated = np.cumsum(ma, axis=0)
    np.testing.assert_allclose(
        accumulated[:, :3, :3], (core.ma_rep(19) @ B).cumsum(axis=0), atol=1e-12
    )
    if horas == "niveles":
        accumulated[:, 2, :] = np.asarray(ma)[:, 2, :]  # las horas ya son un nivel
    s = np.cumsum(accumulated**2, axis=0)
    s = 100 * s / s.sum(axis=2, keepdims=True)
    rows = [
        (v, h, *s[h - 1, i, :3], s[h - 1, i, 3:].sum())
        for h in (1, 8, 20)
        for i, v in enumerate(d)
    ]
    out = pd.DataFrame(
        rows,
        columns=[
            "variable",
            "h",
            "equipo",
            "neutral",
            "otro_Fisher",
            "resto_agregados",
        ],
    )
    np.testing.assert_allclose(out.iloc[:, 2:].sum(axis=1), 100)
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for d, nombre in [
        (proyecciones(), "epu_paises_lp"),
        (proyecciones(True), "epu_paises_trabajo_lp"),
        (varianza(), "fisher_agregados_fevd"),
        (varianza("niveles"), "fisher_agregados_fevd_niveles"),
    ]:
        d.to_csv(OUT / f"{nombre}.csv", index=False)
        print(d.round(2).to_string(index=False))
