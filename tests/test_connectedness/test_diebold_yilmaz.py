import warnings

import numpy as np
import pandas as pd
import pytest

from puremacro.connectedness.diebold_yilmaz import spillover_index


def test_spillover_independent_series_low_total():
    """Two independent processes -> total spillover should be small."""
    rng = np.random.default_rng(11)
    T = 300
    df = pd.DataFrame({
        "y1": rng.standard_normal(T).cumsum(),
        "y2": rng.standard_normal(T).cumsum(),
    })
    out = spillover_index(df, var_lags=2, fevd_horizon=10)
    for k in ("total", "directional_to", "directional_from", "net", "pairwise_matrix"):
        assert k in out
    # Total spillover (in %) should be low for independent series
    assert out["total"] < 30


def test_spillover_correlated_series_high_total():
    """Two highly co-moving series (driven by a common factor) -> high spillover."""
    rng = np.random.default_rng(13)
    T = 300
    common = rng.standard_normal(T).cumsum()
    df = pd.DataFrame({
        "y1": common + 0.3 * rng.standard_normal(T),
        "y2": common + 0.3 * rng.standard_normal(T),
    })
    out = spillover_index(df, var_lags=2, fevd_horizon=10)
    assert out["total"] > 30  # most variance comes from "shared" identification


# ---------------------------------------------------------------------------
# Regression test for the gfevd units bug (fixed after 1.9.0).
# ---------------------------------------------------------------------------
def test_gfevd_is_invariant_to_the_units_of_a_variable():
    """Pesaran-Shin GFEVD does not depend on how a variable is scaled.

    The estimand is exactly invariant to y -> D y for diagonal positive D:
    under it A_i -> D A_i D^-1 and Sigma -> D Sigma D, so the numerator picks
    up d_i^2 d_j^2 / d_j^2 = d_i^2 and the denominator picks up the same
    d_i^2, term by term.

    `gfevd` used to divide by `np.maximum(sigma_jj, 1e-12)`. An ABSOLUTE floor
    cannot be invariant to a change of units, because whether a variance falls
    under it depends on the units the caller chose. On this fixture the total
    connectedness index moved from 13.43 to 39.48 as one variable was rescaled
    from 1e-3 to 1e-10 — a spillover index that depends on whether the series
    is measured in billions or trillions. It was silent, and every intermediate
    answer stayed plausible.
    """
    import numpy as np
    from puremacro.var.irf import gfevd

    A = np.array([[0.5, 0.1, 0.0], [0.0, 0.4, 0.2], [0.1, 0.0, 0.55]])
    L = np.array([[1.0, 0.0, 0.0], [0.35, 1.4, 0.0], [0.2, -0.3, 0.9]])
    Sigma = L @ L.T
    H = 12

    def total_connectedness(theta):
        t = theta[-1]
        return 100.0 * (t.sum() - np.trace(t)) / t.sum()

    base = gfevd([A], Sigma, horizon=H)
    base_total = total_connectedness(base)
    for s in (1e3, 1e-3, 1e-6, 1e-8, 1e-10):
        D = np.diag([1.0, 1.0, s])
        Di = np.linalg.inv(D)
        theta = gfevd([D @ A @ Di], D @ Sigma @ D, horizon=H)
        assert np.allclose(theta, base, atol=1e-10), (
            f"GFEVD shares changed when variable 3 was rescaled by {s:g}: "
            f"max deviation {np.abs(theta - base).max():.3e}"
        )
        assert abs(total_connectedness(theta) - base_total) < 1e-8, (
            f"total connectedness moved from {base_total:.4f} to "
            f"{total_connectedness(theta):.4f} on a pure change of units"
        )


def test_gfevd_reports_a_degenerate_variance_rather_than_flooring_it():
    """A zero shock variance has no defined GFEVD column, so it must raise.

    It used to be floored to 1e-12 and the run continued, producing shares for
    a shock that has no variance.
    """
    import numpy as np
    import pytest
    from puremacro.var.irf import gfevd

    Sigma = np.diag([1.0, 0.0])
    with pytest.raises(np.linalg.LinAlgError, match="non-positive diagonal"):
        gfevd([np.array([[0.5, 0.0], [0.0, 0.5]])], Sigma, horizon=4)


# ---------------------------------------------------------------------------
# Horizon convention and missing rows, against a computation written out here
# ---------------------------------------------------------------------------

def _simulated_panel(T=400, seed=5):
    rng = np.random.default_rng(seed)
    A = np.array([[0.4, 0.2, 0.0], [0.0, 0.5, 0.2], [0.3, 0.0, 0.3]])
    L = np.array([[1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.2, 0.4, 1.0]])
    y = np.zeros((T, 3))
    for t in range(1, T):
        y[t] = A @ y[t - 1] + L @ rng.standard_normal(3)
    return pd.DataFrame(y, columns=["a", "b", "c"], index=pd.date_range("2000-01-31", periods=T, freq="ME"))


def _dy2012_total(y, steps, usable=None):
    """Diebold-Yilmaz (2012), eqs. (2)-(5), for a VAR(1) fitted by least squares.

    theta_ij = sum_{h=0}^{H-1} (e_i' A^h S e_j)^2 / s_jj / sum_{h=0}^{H-1} e_i' A^h S A^h' e_i
    """
    usable = np.ones(len(y) - 1, dtype=bool) if usable is None else usable
    X = np.column_stack([np.ones(len(y) - 1), y[:-1]])[usable]
    Y = y[1:][usable]
    B = np.linalg.solve(X.T @ X, X.T @ Y)
    A, resid = B[1:].T, Y - X @ B
    S = resid.T @ resid / (len(Y) - X.shape[1])
    n = len(S)
    theta = np.empty((n, n))
    for i in range(n):
        powers = [np.linalg.matrix_power(A, h) for h in range(steps)]
        mse = sum(P[i] @ S @ P[i] for P in powers)
        for j in range(n):
            theta[i, j] = sum((P[i] @ S[:, j]) ** 2 for P in powers) / S[j, j] / mse
    theta /= theta.sum(axis=1, keepdims=True)
    return 100.0 * (theta.sum() - np.trace(theta)) / n


@pytest.mark.parametrize("steps", [1, 2, 3, 12])
def test_fevd_horizon_counts_steps_ahead(steps):
    df = _simulated_panel()
    out = spillover_index(df, var_lags=1, fevd_horizon=steps)
    assert out["total"] == pytest.approx(_dy2012_total(df.to_numpy(), steps), rel=1e-9)
    # An integer that arrives as a float, for instance from a parameter table.
    assert spillover_index(df, var_lags=1, fevd_horizon=float(steps))["total"] == out["total"]


def test_one_step_shares_are_squared_residual_correlations():
    """At H = 1 the sums have one term, A_0 = I, so theta_ij is corr(u_i, u_j)^2."""
    df = _simulated_panel()
    y = df.to_numpy()
    X = np.column_stack([np.ones(len(y) - 1), y[:-1]])
    resid = y[1:] - X @ np.linalg.solve(X.T @ X, X.T @ y[1:])
    share = np.corrcoef(resid, rowvar=False) ** 2
    share /= share.sum(axis=1, keepdims=True)
    out = spillover_index(df, var_lags=1, fevd_horizon=1)
    np.testing.assert_allclose(out["pairwise_matrix"], share, rtol=1e-4)
    # With one step the Cholesky decomposition leaves the first variable to its own shock.
    chol = spillover_index(df, var_lags=1, fevd_horizon=1, identification="cholesky")
    np.testing.assert_allclose(chol["pairwise_matrix"][0], [1.0, 0.0, 0.0], atol=1e-15)
    for bad in (0, -1, 1.5):
        with pytest.raises(ValueError, match="fevd_horizon"):
            spillover_index(df, fevd_horizon=bad)


def test_missing_rows_break_the_lags_instead_of_joining_them():
    df = _simulated_panel()
    df.iloc[[50, 120, 121], 1] = np.nan
    y = df.to_numpy()
    ok = np.isfinite(y).all(axis=1)
    usable = ok[1:] & ok[:-1]
    expected = _dy2012_total(np.nan_to_num(y), 5, usable=usable)
    with pytest.warns(UserWarning, match="3 of 400 rows have missing values, 3 of them inside"):
        out = spillover_index(df, var_lags=1, fevd_horizon=5)
    assert out["total"] == pytest.approx(expected, rel=1e-9)


def test_late_starting_series_shorten_the_sample():
    df = _simulated_panel()
    ragged = df.copy()
    ragged.iloc[:30, 0] = np.nan
    with pytest.warns(UserWarning, match="30 of 400 rows have missing values, 0 of them inside"):
        out = spillover_index(ragged, var_lags=1, fevd_horizon=5, window=100)
    ref = spillover_index(df.iloc[30:], var_lags=1, fevd_horizon=5, window=100)
    assert out["total"] == pytest.approx(ref["total"], rel=1e-12)
    pd.testing.assert_series_equal(out["total_series"], ref["total_series"])


def test_windows_that_cannot_be_estimated_are_reported():
    df = _simulated_panel(T=200)
    df.iloc[60:130, 2] = 0.0                        # a series that stops moving
    with pytest.warns(UserWarning, match="could not be estimated in"):
        out = spillover_index(df, var_lags=1, fevd_horizon=5, window=40)
    windows = 200 - 40 + 1
    assert len(out["failed_windows"]) > 0
    assert len(out["total_series"]) + len(out["failed_windows"]) == windows
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        clean = spillover_index(_simulated_panel(T=200), var_lags=1, fevd_horizon=5, window=40)
    assert clean["failed_windows"] == [] and len(clean["total_series"]) == windows
    with pytest.raises(ValueError, match="cannot estimate a VAR"):
        spillover_index(df.iloc[:5], var_lags=2)
