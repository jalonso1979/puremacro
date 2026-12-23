"""Bootstrap confidence bands for VAR-based IRFs."""
from __future__ import annotations

import numpy as np

from .estimate import companion, estimate_var
from .irf import irf


def _irf_from_var(Y, p, identify_fn, horizon, **id_kwargs):
    """Helper: fit VAR + identify B0 + compute IRF in one call.

    `identify_fn` is callable as identify_fn(A_list, Sigma, **id_kwargs).
    """
    A_list, _, Sigma, residuals, _ = estimate_var(Y, p)
    B0 = identify_fn(A_list, Sigma, **id_kwargs)
    return irf(A_list, B0, horizon)


def _spectral_radius(A_list) -> float:
    return float(np.abs(np.linalg.eigvals(companion(A_list))).max())


def _simulate_paths(Y_init, A_list, intercept, U):
    """Recursive VAR paths ``(draws, p + T_eff, n)`` from innovations ``U``."""
    p, n = Y_init.shape
    n_draws, T_eff, _ = U.shape
    A_stack = np.hstack(A_list)          # (n, n*p), lags newest-first
    Y = np.empty((n_draws, p + T_eff, n))
    Y[:, :p, :] = Y_init
    for t in range(p, p + T_eff):
        lags = Y[:, t - p:t, :][:, ::-1, :].reshape(n_draws, p * n)
        Y[:, t, :] = lags @ A_stack.T + intercept + U[:, t - p, :]
    return Y


def _coefficient_bias(Y_paths, p, A_list, intercept):
    """Mean of the re-estimated coefficients minus those that generated the paths."""
    bias_A = [np.zeros_like(A) for A in A_list]
    bias_c = np.zeros_like(intercept)
    n_ok = 0
    for path in Y_paths:
        try:
            A_b, c_b, _, _, _ = estimate_var(path, p)
        except np.linalg.LinAlgError:
            continue
        n_ok += 1
        bias_c += c_b - intercept
        for k in range(p):
            bias_A[k] += A_b[k] - A_list[k]
    if n_ok == 0:
        raise np.linalg.LinAlgError(
            "bias correction: the VAR could not be re-estimated on any pilot sample."
        )
    return [b / n_ok for b in bias_A], bias_c / n_ok


def _pilot_bias(Y_arr, p, A_list, intercept, residuals, n_pilot, rng):
    """Coefficient bias estimated on ``n_pilot`` recursive residual-bootstrap samples."""
    if int(n_pilot) < 1:
        raise ValueError(f"n_pilot must be >= 1; got {n_pilot}")
    U = residuals[rng.integers(0, len(residuals), size=(int(n_pilot), len(residuals)))]
    paths = _simulate_paths(Y_arr[:p], A_list, intercept, U)
    return _coefficient_bias(paths, p, A_list, intercept)


def _subtract_bias(A_list, intercept, bias_A, bias_c):
    """Bias-corrected ``(A_list, intercept)`` with Kilian's (1998) stationarity adjustment.

    An estimate with a root on or outside the unit circle is returned as is. If
    the correction itself pushes a root there, the correction is scaled down,
    ``Psi <- delta * Psi`` with ``delta = 1, 0.99, 0.98, ...``, until all roots
    are inside. The same factor applies to the intercept, whose bias offsets
    that of the slopes at the sample mean.
    """
    if _spectral_radius(A_list) >= 1.0:
        return list(A_list), intercept
    scale, delta = 1.0, 1.0
    corrected = [A - b for A, b in zip(A_list, bias_A)]
    while _spectral_radius(corrected) >= 1.0:
        scale *= delta
        delta = max(delta - 0.01, 0.0)
        corrected = [A - scale * b for A, b in zip(A_list, bias_A)]
    return corrected, intercept - scale * bias_c


def _kilian_bias_correct(Y, p, n_pilot=100, rng=None):
    """Bias-corrected ``(A_list, intercept)`` of a VAR(p), Kilian (1998), step 1.

    The bias is the mean deviation of the coefficients re-estimated on
    ``n_pilot`` recursive residual-bootstrap samples.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    A_list, intercept, _, residuals, _ = estimate_var(Y, p)
    bias = _pilot_bias(np.asarray(Y, dtype=float), p, A_list, intercept, residuals, n_pilot, rng)
    return _subtract_bias(A_list, intercept, *bias)


def bootstrap_bands(Y, p, identify_fn, horizon, n_boot=500, alpha=0.10,
                    method="recursive", rng=None, bias_correct=False,
                    n_pilot=100, band="pointwise", n_jobs: int = 1, **id_kwargs):
    """Bootstrap bands for the impulse responses of an identified VAR.

    Returns a dict with ``point``, ``lower``, ``upper`` (each ``(H+1, n, n)``)
    and ``draws``. The pointwise band is Efron's percentile interval of the
    re-estimated responses and ``point`` is their median.

    **Persistent data.** OLS underestimates large autoregressive roots, and the
    bootstrap repeats that bias around the biased estimate. Percentile bands of
    persistent series therefore sit too low and lose coverage beyond the first
    few horizons (Kilian 1998). ``bias_correct=True`` applies his correction.

    method: 'recursive' (residual recursive bootstrap; Kilian-Lutkepohl S12),
            'wild' (Rademacher weights),
            'block' (moving block bootstrap).

    bias_correct: if True, the bias-corrected ("bootstrap-after-bootstrap")
                  interval of Kilian (1998). ``n_pilot`` recursive draws
                  estimate the bias of the coefficients; the bias is
                  subtracted from the estimate before the main bootstrap and
                  from every bootstrap estimate before its responses are
                  computed. A correction that would push a root to the unit
                  circle is scaled down until it does not.

    band: 'pointwise' (default; per-horizon percentile bands) or 'sup-t'
          (Montiel Olea & Plagborg-Møller 2019, Journal of Applied
          Econometrics 34(1)): simultaneous bands
          ``theta_hat +/- c * sd``, where ``sd`` is the bootstrap standard
          deviation and ``c`` the ``1 - alpha`` quantile over draws of the
          largest studentized deviation from ``theta_hat`` across horizons,
          for each (response, shock) pair. ``theta_hat`` is the estimate on
          the sample (computed at the bias-corrected coefficients with
          ``bias_correct=True``) and is returned as ``point``. Horizons whose
          draws are exactly degenerate (e.g. Cholesky impact zeros) collapse
          to the point. The dict gains ``band`` (str) and ``crit_value``
          (n x n array of critical values; NaN where every horizon is
          degenerate). The level is asymptotic: with persistent data and a
          few hundred observations or fewer the whole path is inside less
          often than ``1 - alpha``.

    n_jobs: int, default 1
        Number of parallel worker threads. Set to -1 to use all available CPU
        cores; 0 raises ``ValueError``. Threads are used only where the
        runtime has them (:func:`puremacro.runtime.capabilities`); the
        bootstrap innovations are drawn up front, so the bands do not depend
        on ``n_jobs``.

    References
    ----------
    Kilian, L. (1998). Small-sample confidence intervals for impulse response
        functions. Review of Economics and Statistics 80(2), 218-230.
    """
    if band not in ("pointwise", "sup-t"):
        raise ValueError(f"unknown band {band!r}; use 'pointwise' or 'sup-t'")
    if rng is None:
        rng = np.random.default_rng(42)
    Y_arr = np.asarray(Y, dtype=float)
    T, n = Y_arr.shape
    A_list, intercept, Sigma, residuals, _ = estimate_var(Y, p)
    bias = None
    if bias_correct:
        bias = _pilot_bias(Y_arr, p, A_list, intercept, residuals, n_pilot, rng)
        A_list, intercept = _subtract_bias(A_list, intercept, *bias)
    irfs = np.zeros((n_boot, horizon + 1, n, n))

    # Pre-generate bootstrap innovations (vectorized across draws)
    n_res = len(residuals)
    if method == "recursive":
        all_idx = rng.integers(0, n_res, size=(n_boot, n_res))
        U = residuals[all_idx]
    elif method == "wild":
        all_xi = rng.choice(np.array([-1.0, 1.0]), size=(n_boot, n_res))
        U = residuals[None, :, :] * all_xi[:, :, None]
    elif method == "block":
        block = max(1, int(round(T ** (1 / 3))))
        n_blocks = int(np.ceil(n_res / block))
        U = np.empty((n_boot, n_res, n))
        for b in range(n_boot):
            starts = rng.integers(0, n_res - block + 1, size=n_blocks)
            U[b] = np.concatenate([residuals[s:s + block] for s in starts])[:n_res]
    else:
        raise ValueError(f"unknown method {method!r}")

    Y_all = _simulate_paths(Y_arr[:p], A_list, intercept, U)

    def _eval_draw(b: int) -> np.ndarray:
        try:
            A_b, c_b, Sigma_b, _, _ = estimate_var(Y_all[b], p)
            if bias is not None:
                A_b, _ = _subtract_bias(A_b, c_b, *bias)
            B_b = identify_fn(A_b, Sigma_b, **id_kwargs)
            return irf(A_b, B_b, horizon)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError, Exception):
            return np.full((horizon + 1, n, n), np.nan)

    from puremacro.inference._parallel import _map_draws  # lazy: avoid import cycle

    for b, irf_b in enumerate(
        _map_draws(_eval_draw, range(n_boot), n_jobs, label="bootstrap_bands")
    ):
        irfs[b] = irf_b

    if band == "pointwise":
        point = np.nanpercentile(irfs, 50, axis=0)
        lower = np.nanpercentile(irfs, alpha * 100 / 2, axis=0)
        upper = np.nanpercentile(irfs, 100 - alpha * 100 / 2, axis=0)
        return {"point": point, "lower": lower, "upper": upper, "draws": irfs}

    # band == 'sup-t': joint band per (response, shock) pair across horizons.
    from puremacro.inference.supt import supt_band  # lazy: avoid import cycle

    finite = ~np.isnan(irfs).any(axis=(1, 2, 3))
    good = irfs[finite]
    if good.shape[0] < 20:
        raise ValueError(
            f"sup-t band needs >= 20 fully-finite bootstrap draws; got "
            f"{good.shape[0]} of {n_boot} (failed re-estimations produce NaN "
            f"draws — increase n_boot or inspect the identification)"
        )
    # The band is centred on the estimate, not on the draws: their median
    # repeats the small-sample bias of the estimate a second time.
    point = irf(A_list, identify_fn(A_list, Sigma, **id_kwargs), horizon)
    lower = np.empty_like(point)
    upper = np.empty_like(point)
    crit = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            d = good[:, :, i, j]                      # (n_good, horizon+1)
            # Degenerate horizons (e.g. Cholesky impact restrictions hold in
            # EVERY draw) collapse to the point instead of studentizing 0/0;
            # relative threshold matches supt_band's degeneracy check.
            tiny = 1e-12 * np.maximum(1.0, np.abs(d).max(axis=0))
            active = d.std(axis=0, ddof=1) > tiny
            lower[:, i, j] = point[:, i, j]
            upper[:, i, j] = point[:, i, j]
            if active.any():
                res = supt_band(theta=point[active, i, j],
                                draws=d[:, active],
                                method="bootstrap", alpha=alpha)
                lower[active, i, j] = res.lower
                upper[active, i, j] = res.upper
                crit[i, j] = res.crit_value
    return {"point": point, "lower": lower, "upper": upper, "draws": irfs,
            "band": "sup-t", "crit_value": crit}
