"""Nubes de innovaciones y márgenes laborales de Slides5. Ejecutar como módulo desde MAV."""

from pathlib import Path
import warnings

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.linalg import null_space
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.vector_ar.util import comp_matrix
from statsmodels.tsa.vector_ar.vecm import VECM, coint_johansen

from notebooks import _nbstyle
from scripts.identificacion_a5 import comun, largo_plazo
from scripts.tecnologia_comparada_a5 import raiz_maxima

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "notebooks/data_curso"
OUT = ROOT / "reviews/2026-11-29-slides05-1504"
MARKED = pd.Timestamp("1974-10-01")


def series():
    base = pd.read_csv(DATA / "gali1999.csv", index_col="date", parse_dates=True)
    equipo = pd.read_csv(
        DATA / "PERIC.csv", index_col="observation_date", parse_dates=True
    )
    empleo = pd.read_csv(OUT / "margenes_bls.csv", index_col="date", parse_dates=True)
    d = comun(
        base.join(equipo).join(empleo).loc["1954-10":"2007-10"],
        ["ophnfb", "hoanbs", "cnp16ov", "PERIC", "PRS85006013", "PRS85006023"],
    )
    lv = 100 * np.log(d)
    z = pd.DataFrame(
        dict(
            p=lv.PERIC,
            x=lv.ophnfb,
            l=lv.hoanbs - lv.cnp16ov,
            e=lv.PRS85006013 - lv.cnp16ov,
            j=lv.hoanbs - lv.PRS85006013,
        )
    )
    np.testing.assert_allclose(z.e + z.j, z.l, atol=2e-12)
    # Independently published hours per worker track the H/E identity up to rounding.
    max_gap = (z.j.diff() - lv.PRS85006023.diff()).abs().max()
    assert max_gap < 0.004 and len(z) == 213
    return z.iloc[1:], z.diff().iloc[1:], max_gap


def fitted(changes, cols):
    data = changes[cols]
    model, b, _ = largo_plazo(data)
    if cols[0] == "p":
        b[:, 0] *= -1
    assert raiz_maxima(model) < 1
    p = np.linalg.cholesky(model.sigma_u)
    q = np.linalg.solve(p, b)
    v = np.linalg.solve(p, model.resid.T).T
    eps = v @ q
    np.testing.assert_allclose(q.T @ q, np.eye(len(cols)), atol=1e-10)
    np.testing.assert_allclose(eps @ b.T, model.resid, atol=1e-10)
    assert len(v) == 208
    return model, b, q, v, eps


def save(fig, name):
    fig.savefig(
        ROOT / "graphs" / f"fig_a5_{name}.pdf",
        bbox_inches=fig.bbox_inches,
        metadata={"CreationDate": None},
    )
    plt.close(fig)


def clouds(changes):
    _, _, q, v, eps = fitted(changes, ["x", "l"])
    dates = changes.index[4:]
    index = dates.get_loc(MARKED)
    gali = pd.DataFrame(
        np.column_stack([v, eps]),
        index=dates,
        columns=["v_x", "v_l", "tecnologia", "otro"],
    )
    gali.to_csv(OUT / "nube_gali.csv", index_label="trimestre", float_format="%.8f")
    fig, ax = plt.subplots(figsize=_nbstyle.LAMINA["media"], layout="constrained")
    ax.scatter(*v.T, s=9, facecolor=".64", edgecolors="none", alpha=0.76, zorder=2)
    ax.scatter(*v[index], s=25, facecolors="white", edgecolors=".10", zorder=5)
    ax.annotate(
        "1974T4",
        v[index],
        xytext=(-5, -12),
        textcoords="offset points",
        ha="right",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.35),
        fontsize=7,
    )
    for col, label, style, offset in [(0, "T", "-", (2, -5)), (1, "O", "--", (2, 1))]:
        tip = 2.95 * q[:, col]
        ax.annotate(
            "",
            xy=tip,
            xytext=(0, 0),
            arrowprops=dict(arrowstyle="-|>", lw=1.45, color=".08", linestyle=style),
            zorder=4,
        )
        ax.annotate(
            label, tip, xytext=offset, textcoords="offset points", weight="bold"
        )
    reach = int(np.ceil(np.abs(v).max()))
    ax.set(
        xlabel=r"Productividad, $v_x$",
        ylabel=r"Horas, $v_\ell$",
        xlim=(-reach, reach),
        ylim=(-reach, reach),
        aspect="equal",
    )
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(nbins=5, integer=True, symmetric=True))
    ax.axhline(0, color=".67", lw=0.6)
    ax.axvline(0, color=".67", lw=0.6)
    save(fig, "nube_gali")

    _, _, q, v, eps = fitted(changes, ["p", "x", "l"])
    fisher = pd.DataFrame(
        np.column_stack([v, eps]),
        index=dates,
        columns=["v_p", "v_x", "v_l", "equipo", "neutral", "otro"],
    )
    fisher.to_csv(OUT / "nube_fisher.csv", index_label="trimestre", float_format="%.8f")
    fig = plt.figure(figsize=_nbstyle.LAMINA["ancha"], layout="constrained")
    ax = fig.add_subplot(121, projection="3d", proj_type="ortho", computed_zorder=False)
    lim = int(np.ceil(np.abs(eps).max()))
    for vec in ([[-lim, lim], [0, 0], [0, 0]], [[0, 0], [-lim, lim], [0, 0]], [[0, 0], [0, 0], [-lim, lim]]):
        ax.plot(*vec, color=".55", lw=0.65, ls="--", zorder=1)
    ax.scatter(
        *eps.T,
        s=13,
        facecolor=".38",
        edgecolors=".18",
        linewidths=0.25,
        alpha=0.76,
        depthshade=False,
        zorder=3,
    )
    ax.scatter(
        *eps[index],
        s=48,
        facecolor="white",
        edgecolors=".04",
        linewidths=1.5,
        depthshade=False,
        zorder=6,
    )
    ax.text(
        eps[index, 0] - 0.15,
        eps[index, 1] + 0.45,
        eps[index, 2] + 0.65,
        "1974T4",
        fontsize=6.5,
        color=".06",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.35),
        zorder=7,
    )
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), zlim=(-lim, lim))
    ax.set_box_aspect((1, 1, 1), zoom=1.12)
    # An isometric view gives each structural axis the same projected length.
    ax.view_init(elev=np.degrees(np.arcsin(1 / np.sqrt(3))), azim=-45)
    for axis, label in zip((ax.xaxis, ax.yaxis, ax.zaxis), ("I", "N", "O")):
        axis.set_ticks([-3, 0, 3])
        axis.set_tick_params(labelsize=6.5, pad=-1)
        axis.set_pane_color((1, 1, 1, 1))
        axis.line.set_color(".45")
        axis.line.set_linewidth(0.6)
        axis.set_label_text(label)
        axis.labelpad = -6
    ax.set_title("Tres choques por trimestre", pad=2)
    face = fig.add_subplot(122)
    face.axhline(0, color=".50", lw=0.75, zorder=1)
    face.axvline(0, color=".50", lw=0.75, zorder=1)
    face.scatter(
        *eps[:, :2].T,
        s=14,
        facecolor=".34",
        edgecolors=".16",
        linewidths=0.25,
        alpha=0.80,
        zorder=3,
    )
    face.scatter(
        *eps[index, :2],
        s=46,
        facecolors="white",
        edgecolors=".05",
        linewidths=1.4,
        zorder=5,
    )
    face.annotate(
        "1974T4",
        eps[index, :2],
        xytext=(5, 5),
        textcoords="offset points",
        fontsize=6.5,
        color=".08",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.4),
        zorder=6,
    )
    face.set_title("Vista del plano tecnológico")
    face.set(
        xlim=(-lim, lim),
        ylim=(-lim, lim),
        xticks=[-3, 0, 3],
        yticks=[-3, 0, 3],
        aspect="equal",
        xlabel="Equipo (I)",
        ylabel="Neutral (N)",
    )
    save(fig, "nube_fisher")
    print("1974T4", gali.loc[MARKED].to_dict(), fisher.loc[MARKED].to_dict())


def diagnostics(level, changes):
    rows = []
    for name in ("p", "x", "l", "j", "e"):
        for status, s, term in [
            ("nivel", level[name], "ct" if name in ("p", "x") else "c"),
            ("diferencia", changes[name], "c"),
        ]:
            specifications = (
                [term, "ct"] if status == "nivel" and name in ("j", "e") else [term]
            )
            for det in specifications:
                adf = adfuller(s, maxlag=4, autolag=None, regression=det)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", InterpolationWarning)
                    kp = kpss(s, regression=det, nlags="auto")
                rows.append(
                    [name, status, det, len(s), adf[0], adf[1], kp[0], kp[3]["5%"]]
                )
    pd.DataFrame(
        rows,
        columns=[
            "serie",
            "transformacion",
            "det",
            "n",
            "adf",
            "adf_p",
            "kpss",
            "kpss_critico_5",
        ],
    ).to_csv(OUT / "raices.csv", index=False, float_format="%.7f")
    rows = []
    for cols in (["x", "l"], ["x", "j", "e"], ["p", "x", "l"], ["p", "x", "j", "e"]):
        for order, label in [(0, "constante"), (1, "tendencia")]:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    category=np.exceptions.ComplexWarning,
                    module=r"statsmodels\.tsa\.vector_ar\.vecm",
                )
                fit = coint_johansen(level[cols], det_order=order, k_ar_diff=3)
            np.testing.assert_allclose(fit.eig.imag, 0, atol=1e-11)
            compare = fit.trace_stat > fit.trace_stat_crit_vals[:, 1]
            rank = next(
                (i for i, reject in enumerate(compare) if not reject), len(cols)
            )
            for r, (trace, cv) in enumerate(
                zip(fit.trace_stat, fit.trace_stat_crit_vals[:, 1])
            ):
                rows.append([",".join(cols), label, r, trace, cv, rank])
    pd.DataFrame(
        rows, columns=["sistema", "det", "r", "traza", "critico_5", "rango"]
    ).to_csv(OUT / "cointegracion.csv", index=False, float_format="%.6f")


def margin_responses(changes):
    rng = np.random.default_rng(1504)
    records = []
    for name, cols, labels in [
        ("Galí", ["x", "j", "e"], ["Tecnología"]),
        ("Fisher", ["p", "x", "j", "e"], ["Equipo", "Neutral"]),
    ]:
        model, b, _, _, _ = fitted(changes, cols)
        ntech = len(labels)

        def ir(m, bb):
            margins = (m.ma_rep(4) @ bb).cumsum(axis=0)[:, -2:, :ntech]
            return np.concatenate([margins, margins.sum(axis=1, keepdims=True)], axis=1)

        point = ir(model, b)
        # Remaining nontechnology shocks can rotate freely. Swapping the labor
        # margins leaves both technology columns and their IRFs invariant.
        swapped, bs, _, _, _ = fitted(changes, cols[:-2] + cols[-2:][::-1])
        np.testing.assert_allclose(ir(swapped, bs)[:, [1, 0, 2]], point, atol=3e-10)
        actual = changes[cols].to_numpy()
        boot = np.empty((499, *actual.shape))
        boot[:, :4] = actual[:4]
        res = model.resid - model.resid.mean(axis=0)
        indices = rng.integers(0, len(res), size=(len(boot), len(res)))
        for t in range(4, len(actual)):
            boot[:, t] = model.intercept + res[indices[:, t - 4]]
            for lag, coef in enumerate(model.coefs, 1):
                boot[:, t] += boot[:, t - lag] @ coef.T
        draws = []
        for sim in boot:
            m = VAR(sim).fit(4)
            if raiz_maxima(m) >= 1:
                continue
            psi = m.long_run_effects()
            bb = np.linalg.solve(psi, np.linalg.cholesky(psi @ m.sigma_u @ psi.T))
            if name == "Fisher":
                bb[:, 0] *= -1
            draws.append(ir(m, bb))
        assert len(draws) >= 450
        lo, hi = np.quantile(draws, [0.16, 0.84], axis=0)
        for h in (0, 4):
            for j, var in enumerate(["jornada", "empleo_pc", "horas_pc"]):
                for k, label in enumerate(labels):
                    records.append(
                        [
                            name,
                            label,
                            var,
                            h,
                            point[h, j, k],
                            lo[h, j, k],
                            hi[h, j, k],
                            len(draws),
                        ]
                    )
    pd.DataFrame(
        records,
        columns=[
            "sistema",
            "choque",
            "serie",
            "h",
            "respuesta",
            "p16",
            "p84",
            "replicas",
        ],
    ).to_csv(OUT / "respuestas_margenes.csv", index=False, float_format="%.7f")


def fisher_vecm(level):
    cols = ["p", "x", "j", "e"]
    fit = VECM(
        level[cols].to_numpy(), k_ar_diff=3, coint_rank=1, deterministic="co"
    ).fit()
    ap, bp = null_space(fit.alpha.T), null_space(fit.beta.T)
    short = np.eye(4) - sum(np.hsplit(fit.gamma, 3))
    long = bp @ np.linalg.solve(ap.T @ short @ bp, ap.T)
    np.testing.assert_allclose(fit.beta.T @ long, 0, atol=2e-12)
    # The largest transitory eigenvalue is 0.99876 in this specification.
    # Matrix powers check convergence without storing the full MA sequence.
    companion = comp_matrix(fit.var_rep)
    np.testing.assert_allclose(
        np.linalg.matrix_power(companion, 32000)[:4, :4], long, atol=2e-6
    )
    p = np.linalg.cholesky(fit.sigma_u)
    mp, mx = (long @ p)[:2]
    specific = -mp / np.linalg.norm(mp)
    neutral = mx - (mx @ specific) * specific
    neutral /= np.linalg.norm(neutral)
    axes = np.column_stack((specific, neutral))
    np.testing.assert_allclose(axes.T @ axes, np.eye(2), atol=2e-12)
    assert abs(mp @ neutral) < 2e-12 and mp @ specific < 0 and mx @ neutral > 0
    responses = fit.ma_rep(4) @ p @ axes
    rows = []
    for h in (0, 4):
        for k, label in enumerate(("Equipo", "Neutral")):
            j, e = responses[h, 2:, k]
            rows.append([label, h, j, e, j + e, fit.nobs])
    pd.DataFrame(
        rows, columns=["choque", "h", "jornada", "empleo_pc", "horas_pc", "n"]
    ).to_csv(OUT / "fisher_vecm.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    lv, dh, gap = series()
    _nbstyle.apply_style("papel", perfil="lamina")
    clouds(dh)
    diagnostics(lv, dh)
    margin_responses(dh)
    fisher_vecm(lv)
    print("Cambio máximo frente a la jornada publicada, en puntos de logaritmo", gap)
