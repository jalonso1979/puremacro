"""Where the data-driven debt projection starts, and what it does to the VAR.

References: the conditional mean of a VAR(1), ``mu + A^h (y_T - mu)``, with
``A`` estimated by least squares in the test, and the debt recursion
``d_t = d_{t-1} (1 + (r_t - g_t)/100) - pb_t/100`` (annual data).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from puremacro.sovereign import fit_stochastic_dsa_from_data, simulate_stochastic_dsa

MU = np.array([1.5, 2.0, -1.0])
A = np.array([[0.5, -0.1, 0.0], [0.1, 0.6, 0.0], [0.2, 0.0, 0.6]])


def _history(T: int = 60, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = np.empty((T, 3))
    y[0] = MU
    for t in range(1, T):
        y[t] = MU + A @ (y[t - 1] - MU) + rng.normal(0, [1.5, 0.6, 0.8])
    out = pd.DataFrame(y, columns=["g", "r", "pb"], index=pd.RangeIndex(1960, 1960 + T))
    out.iloc[-1] = [-6.0, 5.0, -9.0]              # the history ends in a crisis
    out["debt"] = 0.9
    return out


def _debt_path(d0: float, states: np.ndarray) -> np.ndarray:
    path = [d0]
    for g, r, pb in states:
        path.append(path[-1] * (1 + (r - g) / 100) - pb / 100)
    return np.array(path)


def _forecast(start, mu, a, horizon):
    dev, out = np.asarray(start) - mu, []
    for _ in range(horizon):
        dev = a @ dev
        out.append(mu + dev)
    return np.array(out)


def test_projection_starts_from_the_last_observation():
    df = _history()
    y = df[["g", "r", "pb"]].to_numpy()
    mu = y.mean(axis=0)
    coef, *_ = np.linalg.lstsq(y[:-1] - mu, y[1:] - mu, rcond=None)
    expected = _debt_path(0.9, _forecast(y[-1], mu, coef.T, 5))
    kwargs = dict(horizon=5, n_sims=50, frequency="annual", use_bohn_reaction=False)
    res = fit_stochastic_dsa_from_data(df, **kwargs)
    np.testing.assert_allclose(res.baseline_path, expected, rtol=1e-12)
    np.testing.assert_allclose(res.macro_paths[:, 0, :], np.tile(y[-1], (50, 1)))
    assert res.metadata["initial_state"] == [-6.0, 5.0, -9.0]
    # The crisis raises first-year debt by about four points of GDP over the mean start.
    at_mean = fit_stochastic_dsa_from_data(df, initial_state="mean", **kwargs)
    np.testing.assert_allclose(at_mean.baseline_path, _debt_path(0.9, np.tile(mu, (5, 1))), rtol=1e-12)
    assert res.baseline_path[1] - at_mean.baseline_path[1] > 0.03
    # Any sequence of three numbers is a starting point, with d0 read from the debt column.
    for given in ([0.0, 1.0, 2.0], np.array([0.0, 1.0, 2.0]),
                  pd.Series([0.0, 1.0, 2.0]), pd.Series([1.0, 2.0, 0.0], index=["r", "pb", "g"])):
        res = fit_stochastic_dsa_from_data(df, initial_state=given, **kwargs)
        np.testing.assert_allclose(
            res.baseline_path, _debt_path(0.9, _forecast([0.0, 1.0, 2.0], mu, coef.T, 5)), rtol=1e-12)
    with pytest.raises(ValueError, match="initial_state must be 'last'"):
        fit_stochastic_dsa_from_data(df, initial_state="median", **kwargs)


def test_simulation_from_a_given_state_matches_the_recursion():
    start = np.array([-3.0, 4.0, -5.0])
    res = simulate_stochastic_dsa(d0=0.8, mu=MU, A=A, horizon=6, n_sims=3, shocks=False,
                                  frequency="annual", initial_state=start)
    expected = _debt_path(0.8, _forecast(start, MU, A, 6))
    np.testing.assert_allclose(res.baseline_path, expected, rtol=1e-13)
    np.testing.assert_allclose(res.paths, np.tile(expected, (3, 1)), rtol=1e-13)
    with pytest.raises(ValueError, match="three finite numbers"):
        simulate_stochastic_dsa(initial_state=[1.0, 2.0])


def test_discretionary_shift_acts_in_full_from_the_first_period():
    kwargs = dict(d0=0.8, mu=MU, A=A, horizon=6, n_sims=3, shocks=False, frequency="annual",
                  initial_state=[-3.0, 4.0, -5.0], store_macro_paths=True)
    base = simulate_stochastic_dsa(**kwargs)
    shifted = simulate_stochastic_dsa(pb_shift=1.0, **kwargs)
    np.testing.assert_allclose(shifted.macro_paths[..., 2] - base.macro_paths[..., 2], 1.0)
    np.testing.assert_allclose(shifted.macro_paths[..., :2], base.macro_paths[..., :2])


def test_missing_rows_do_not_create_false_lag_pairs():
    df = _history()
    df.iloc[[10, 25, 26], 1] = np.nan
    y = df[["g", "r", "pb"]]
    mu = y.dropna().to_numpy().mean(axis=0)
    dev = y.to_numpy() - mu
    ok = np.isfinite(dev).all(axis=1)
    pairs = [(t - 1, t) for t in range(1, len(y)) if ok[t - 1] and ok[t]]
    lag, now = (dev[list(ix)] for ix in zip(*pairs))
    coef, *_ = np.linalg.lstsq(lag, now, rcond=None)
    res = fit_stochastic_dsa_from_data(df, horizon=2, n_sims=5, use_bohn_reaction=False)
    np.testing.assert_allclose(res.metadata["var_A"], coef.T, rtol=1e-10)
    assert res.metadata["n_obs_var"] == 57 and res.metadata["n_lag_pairs_var"] == len(pairs) == 54


def test_scaling_a_nearly_non_stationary_var_is_reported():
    df = _history()
    df["r"] = np.linspace(1.0, 9.0, len(df)) + 0.05 * df["r"]      # a trending rate
    y = df[["g", "r", "pb"]].to_numpy()
    dev = y - y.mean(axis=0)
    coef, *_ = np.linalg.lstsq(dev[:-1], dev[1:], rcond=None)
    radius = np.max(np.abs(np.linalg.eigvals(coef.T)))
    assert 0.98 <= radius < 1.0
    kwargs = dict(horizon=3, n_sims=5, use_bohn_reaction=False)
    with pytest.warns(UserWarning, match=f"spectral radius {radius:.4f}"):
        res = fit_stochastic_dsa_from_data(df, **kwargs)
    assert res.metadata["var_rescaled"] is True
    assert res.metadata["var_spectral_radius"] == pytest.approx(radius, rel=1e-10)
    np.testing.assert_allclose(res.metadata["var_A_ols"], coef.T, rtol=1e-8)
    np.testing.assert_allclose(res.metadata["var_A"], coef.T * 0.95 / radius, rtol=1e-8)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        raw = fit_stochastic_dsa_from_data(df, stabilize=False, **kwargs)
        stationary = fit_stochastic_dsa_from_data(_history(), **kwargs)
    np.testing.assert_allclose(raw.metadata["var_A"], coef.T, rtol=1e-8)
    assert stationary.metadata["var_rescaled"] is False


def test_debt_and_macro_data_that_end_on_different_dates_are_reported():
    df = _history()
    df.loc[2019, "r"] = np.nan
    with pytest.warns(UserWarning, match="debt starts at row 2019 but .* is row 2018"):
        res = fit_stochastic_dsa_from_data(df, horizon=2, n_sims=5, use_bohn_reaction=False)
    assert res.metadata["initial_state"] == list(df.loc[2018, ["g", "r", "pb"]])
