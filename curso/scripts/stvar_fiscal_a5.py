"""Estima el VAR fiscal de transición suave del Mazo 5 con los datos archivados."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import block_diag, cholesky, solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import expit
from notebooks import _nbstyle


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reviews/2026-11-29-slides05-tarde"
LOWER = np.tril_indices(3)
DIAG = np.array([0, 2, 5])


def covariances(params):
    covs, derivatives = [], []
    for values in params.reshape(2, 6):
        factor = np.zeros((3, 3))
        factor[LOWER] = values
        factor[np.diag_indices(3)] = np.exp(values[DIAG])
        covs.append(factor @ factor.T)
        group = []
        for i, j in zip(*LOWER):
            dl = np.zeros_like(factor)
            dl[i, j] = factor[i, i] if i == j else 1
            group.append(dl @ factor.T + factor @ dl.T)
        derivatives.append(group)
    return np.array(covs), np.array(derivatives)


def design(data, indicator):
    # Matlab code_fullsample(-3,3). The four indicator lags share coefficients.
    levels = data[["Gov", "Tax", "GDP"]] * 100
    cycle = data[indicator]
    lags = pd.concat([levels.shift(lag) for lag in (1, 2, 3)], axis=1)
    controls = pd.concat([cycle.shift(lag) for lag in (1, 2, 3, 4)], axis=1)
    keep = (data.Year * 4 + data.Quarter).between(1949 * 4 + 3, 2008 * 4 + 4)
    keep &= controls.notna().all(axis=1)
    recess = expit(-3 * (controls.loc[keep].iloc[:, 0].to_numpy() - .8))
    weights = np.column_stack((1 - recess, recess))
    x = np.column_stack([w[:, None] * lags.loc[keep].to_numpy() for w in weights.T]
                        + [np.ones(keep.sum()), controls.loc[keep].to_numpy()])
    share = np.exp((levels.GDP[keep] - levels.Gov[keep]) / 100).mean()
    return levels.loc[keep].to_numpy(), x, weights, share, data.loc[keep, ["Year", "Quarter"]]


def estimate(y, x, weights):
    q, r = np.linalg.qr(x, mode="reduced")
    n, k = q.shape
    qq = (q[:, :, None] * q[:, None, :]).reshape(n, -1)

    def profile(params, details=False):
        covs, dcov = covariances(params)
        omega = np.einsum("ts,sab->tab", weights, covs)
        precision = np.linalg.inv(omega)
        normal = (qq.T @ precision.reshape(n, 9)).reshape(k, k, 3, 3)
        normal = normal.transpose(0, 2, 1, 3).reshape(3*k, 3*k)
        rhs = q.T @ np.einsum("tab,tb->ta", precision, y)
        beta = solve(normal, rhs.ravel(), assume_a="pos").reshape(k, 3)
        residual = y - q @ beta
        score_mean = np.einsum("tab,tb->ta", precision, residual)
        nll = .5 * (np.linalg.slogdet(omega)[1].sum() + (residual * score_mean).sum())
        gradient_cov = .5 * (precision - score_mean[:, :, None] * score_mean[:, None, :])
        grad = np.einsum("tab,ts,skab->sk", gradient_cov, weights, dcov)
        if details:
            domega = np.einsum("ts,sjab->tsjab", weights, dcov).reshape(n, 12, 3, 3)
            wd = np.einsum("tab,tjbc->tjac", precision, domega)
            info_cov = .5 * np.einsum("tpab,tqba->pq", wd, wd)
            return beta, normal, info_cov, nll
        return nll, grad.ravel()

    errors = y - q @ (q.T @ y)
    start = cholesky(errors.T @ errors / n, lower=True)[LOWER]
    start[DIAG] = np.log(start[DIAG])
    # Two dispersed starts check the same optimum and covariance positivity.
    fits = []
    for delta in (0., .2):
        start2 = np.tile(start, (2, 1))
        start2[0, DIAG] -= delta
        start2[1, DIAG] += delta
        fit = minimize(profile, start2.ravel(), jac=True, method="L-BFGS-B",
                       bounds=[(-9, 5) if i % 6 in DIAG else (-30, 30)
                               for i in range(12)],
                       options={"maxiter": 800, "ftol": 1e-13, "gtol": 1e-6})
        if not fit.success:
            raise RuntimeError(fit.message)
        fits.append(fit)
    if abs(fits[0].fun - fits[1].fun) > .0001:
        raise RuntimeError("Los puntos iniciales dan verosimilitudes distintas")
    fit = min(fits, key=lambda item: item.fun)
    beta, normal, info_cov, nll = profile(fit.x, details=True)
    return r, beta, fit.x, normal, info_cov, nll, np.max(np.abs(fit.jac))


def impulse(beta, covs, share, horizon=20):
    """First recursive innovation, fixed state, one currency unit of G at impact."""
    responses = np.zeros((2, horizon, 3))
    mult = np.empty((2, horizon))
    for s in range(2):
        ar = beta[9*s:9*(s+1)].reshape(3, 3, 3).transpose(0, 2, 1)
        responses[s, 0] = covs[s, :, 0] / covs[s, 0, 0]
        for h in range(1, horizon):
            responses[s, h] = sum(ar[j] @ responses[s, h-j-1] for j in range(min(3, h)))
        responses[s, :, 2] *= share
        mult[s] = responses[s, :, 2].cumsum() / responses[s, :, 0].cumsum()
    return responses, mult


def calculate(data, indicator, draws=1999):
    y, x, w, share, dates = design(data, indicator)
    r, beta_q, params, info_b, info_c, nll, grad = estimate(y, x, w)
    beta = solve_triangular(r, beta_q)
    covs, _ = covariances(params)
    resp, mult = impulse(beta, covs, share)
    # Pointwise simulation from expected conditional Gaussian information.
    rng = np.random.default_rng(5984)
    info = block_diag(info_b, info_c)
    deltas = solve_triangular(cholesky(info), rng.standard_normal((len(info), draws))).T
    sim = []
    for delta in deltas:
        bd = solve_triangular(r, beta_q + delta[:-12].reshape(beta_q.shape))
        cd, _ = covariances(params + delta[-12:])
        ir, _ = impulse(bd, cd, share)
        sim.append(ir[:, :, [0, 2]])
    sim = np.array(sim)
    records = []
    for s, name in enumerate(("Expansión", "Recesión")):
        for h in range(mult.shape[1]):
            g_sum = sim[:, s, :h+1, 0].sum(axis=1)
            y_sum = sim[:, s, :h+1, 1].sum(axis=1)
            lo_g, hi_g = np.quantile(g_sum, [.05, .95])
            # Ratios lose their interpretation when the denominator can cross zero.
            lo, hi = np.quantile(y_sum/g_sum, [.05, .95]) if lo_g*hi_g > 0 else (np.nan, np.nan)
            records.append((name,h,resp[s,h,0],resp[s,h,2],mult[s,h],lo,hi,lo_g,hi_g))
    frame = pd.DataFrame(records, columns=["estado","h","gasto","producto","multiplicador",
                                          "p05","p95","gasto_acum_p05","gasto_acum_p95"])
    diagnostics = dict(indicador=indicator, n=len(y), inicio=dates.iloc[0].tolist(),
                       fin=dates.iloc[-1].tolist(), razon_Y_G=share,
                       peso_medio_recesion=w[:, 1].mean(), nll_sin_constante=nll,
                       max_gradiente=grad, min_eig_E=np.linalg.eigvalsh(covs[0]).min(),
                       min_eig_R=np.linalg.eigvalsh(covs[1]).min())
    return frame, diagnostics


def plot(frame):
    _nbstyle.apply_style("papel", perfil="lamina")
    fig, axes = plt.subplots(1, 2, figsize=_nbstyle.LAMINA["ancha_baja"], layout="constrained")
    for s, (name, group) in enumerate(frame.groupby("estado",sort=False)):
        style = dict(c=(".43", ".10")[s], ls=("--", "-")[s])
        for ax, column in zip(axes, ("producto","multiplicador")):
            ax.plot(group.h, group[column], label=name, **style)
    for ax, title in zip(axes, ("PIB por peso inicial de compras", "Multiplicador acumulado")):
        ax.axhline(0, color=".58", lw=.6)
        ax.set(xlim=(0, 19), xticks=[0,3,7,11,15,19], xlabel="Trimestres desde el choque")
        ax.set_title(title, loc="left")
        _nbstyle.etiquetar(ax, donde="auto", fuera=False)
        ax.spines[["top","right"]].set_visible(False)
    path = ROOT/"graphs/fig_a5_stvar_fiscal.pdf"
    fig.savefig(path, bbox_inches="tight", pad_inches=.055, metadata={"CreationDate": None})
    plt.close(fig)


def main():
    data = pd.read_csv(OUT / "datos_ag.csv")
    # A seven-quarter centered average shifted back three dates ends at t.
    # This preserves the authors' growth vintage, rounding and initial observation.
    data["GDP_MA_atras"] = data.GDP_MA.shift(3)
    assert design(data,"GDP_MA")[4].equals(design(data,"GDP_MA_atras")[4])
    diagnostics = []
    for indicator, slug in [("GDP_MA","centrado"), ("GDP_MA_atras","retrospectivo")]:
        frame, receipt = calculate(data, indicator)
        frame.to_csv(OUT / f"stvar_{slug}.csv",index=False,float_format="%.7f")
        diagnostics.append(receipt)
        if slug == "centrado":
            plot(frame)
        print(slug, frame.loc[frame.h.isin([0,3,7,19]),
                             ["estado","h","multiplicador","p05","p95"]].to_string(index=False))
    pd.DataFrame(diagnostics).to_csv(OUT/"stvar_diagnostico.csv",index=False)


if __name__ == "__main__":
    main()
