"""The bands of the two quantile regressions are the pairs bootstrap they document."""
from __future__ import annotations

from importlib import import_module

import numpy as np
import pandas as pd

from puremacro.lp.quantile import _qreg

# puremacro.gar re-exports the function qar under the name of its module.
qar_module = import_module("puremacro.gar.qar")
lpq_module = import_module("puremacro.lp.quantile")


def _pairs_band(y, X, tau, pick, n_boot, alpha, rng):
    """Percentile band of ``pick @ beta`` over independent draws of rows."""
    n = len(y)
    draws = []
    for _ in range(n_boot):
        rows = rng.integers(0, n, size=n)
        draws.append(pick @ _qreg(y[rows], X[rows], tau))
    return np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])


def _ar1(T=60, seed=1):
    e = np.random.default_rng(seed).standard_normal(T)
    y = np.zeros(T)
    for t in range(1, T):
        y[t] = 0.6 * y[t - 1] + e[t]
    return y


def test_qar_bands_are_a_pairs_bootstrap():
    y = _ar1()
    out = qar_module.qar(y, quantiles=[0.5], horizons=[1], p=1, n_boot=20, alpha=0.2, seed=3)
    # Row t holds (y_{t+1}; 1, y_t), from t = p on; the band is for the forecast at the last y.
    X = np.column_stack([np.ones(58), y[1:-1]])
    band = _pairs_band(y[2:], X, 0.5, np.array([1.0, y[-1]]), 20, 0.2, np.random.default_rng(3))
    np.testing.assert_allclose(out[["lo", "hi"]].to_numpy()[0], band, atol=1e-10)
    assert "pairs bootstrap" in qar_module.__doc__
    assert "stationary" not in qar_module.__doc__ and "rank-test" not in qar_module.__doc__


def test_lp_quantile_bands_are_a_pairs_bootstrap():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"y": _ar1(), "x": rng.standard_normal(60)})
    out = lpq_module.lp_quantile(df, "y", "x", quantiles=[0.5], horizons=[1], n_lags=1,
                                 n_boot=20, alpha=0.2, seed=3)
    y, x = df["y"].to_numpy(), df["x"].to_numpy()
    t = np.arange(1, 59)
    X = np.column_stack([np.ones(58), x[t], x[t - 1], y[t - 1]])
    band = _pairs_band(y[t + 1] - y[t - 1], X, 0.5, np.array([0.0, 1.0, 0.0, 0.0]), 20, 0.2,
                       np.random.default_rng(3))
    np.testing.assert_allclose(out[["lo", "hi"]].to_numpy()[0], band, atol=1e-10)
    assert "pairs bootstrap" in lpq_module.__doc__ and "block" not in lpq_module.__doc__
