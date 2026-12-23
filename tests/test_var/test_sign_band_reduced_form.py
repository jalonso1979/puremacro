"""Sign-restriction bands carry reduced-form estimation uncertainty.

References used here are independent of the package: a hand-written sampler of
the Uhlig (2005, Journal of Monetary Economics 52(2), 381-419) posterior built
on SciPy distributions, closed-form moments of the inverse-Wishart, and the
central-probability content of the returned intervals.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import invwishart

from puremacro.var.estimate import estimate_var
from puremacro.var.identify import narrative_sign_svar, sign_restrictions
from puremacro.var.identify._niw import draw_niw, niw_posterior, split_coefficients
from puremacro.var.irf import irf
from puremacro.var.svar import svar_sign_narrative

A1 = np.array([[0.6, 0.1], [-0.1, 0.5]])
B0 = np.array([[1.0, -0.6], [0.5, 0.9]])
H = 8
SIGNS = {(0, 0, 0): 1, (1, 0, 0): 1}


def _data(T: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Y = np.zeros((T + 100, 2))
    for t in range(1, T + 100):
        Y[t] = A1 @ Y[t - 1] + B0 @ rng.standard_normal(2)
    return Y[100:]


def _reference_draws(Y: np.ndarray, n_try: int, seed: int) -> np.ndarray:
    """Posterior draws of the shock-0 response, VAR(1), signs (+, +) at impact.

    Sigma ~ IW(S, T_eff - k) from SciPy, B | Sigma ~ MN(ols, (X'X)^-1, Sigma) and
    one rotation per draw. For two variables the first column of a Haar matrix
    is a uniform point on the circle.
    """
    rng = np.random.default_rng(seed)
    X = np.column_stack([np.ones(len(Y) - 1), Y[:-1]])
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ Y[1:]
    U = Y[1:] - X @ b
    Sigma = invwishart(df=len(U) - 3, scale=U.T @ U).rvs(size=n_try, random_state=rng)
    L = np.linalg.cholesky(Sigma)
    angle = rng.uniform(0.0, 2.0 * np.pi, size=n_try)
    impact = np.einsum("dij,jd->di", L, np.stack([np.cos(angle), np.sin(angle)]))
    noise = np.linalg.cholesky(XtX_inv) @ rng.standard_normal((n_try, 3, 2))
    A = np.swapaxes(b + noise @ np.swapaxes(L, 1, 2), 1, 2)[:, :, 1:]
    keep = impact.min(axis=1) > 0
    path = [impact[keep]]
    for _ in range(H):
        path.append(np.einsum("dij,dj->di", A[keep], path[-1]))
    return np.stack(path, axis=1)


def _width_ratio(lo, hi, ref_draws, q):
    ref = np.quantile(ref_draws, 1 - q, axis=0) - np.quantile(ref_draws, q, axis=0)
    return (hi - lo) / ref


# ---------------------------------------------------------------------------
# The posterior sampler
# ---------------------------------------------------------------------------


def test_posterior_draws_match_closed_form_moments():
    """E[Sigma] = S / (df - n - 1); E[B] = OLS; Var(vec B) = E[Sigma] kron (X'X)^-1."""
    Y = _data(60)
    est = estimate_var(Y, 1)
    post = niw_posterior(est.X, Y[1:], p=1, name="test")
    assert post.df == 59 - 3
    B, P = draw_niw(post, 60_000, np.random.default_rng(1))
    Sigma = P @ np.swapaxes(P, -1, -2)
    S = est.resid.T @ est.resid
    expected = S / (post.df - 2 - 1)
    np.testing.assert_allclose(Sigma.mean(axis=0), expected, rtol=0.01, atol=0.01)
    np.testing.assert_allclose(B.mean(axis=0), post.B_hat, atol=0.004)
    np.testing.assert_allclose(split_coefficients(post.B_hat, 1)[0], est.A_list[0], atol=1e-12)
    vec = B.transpose(0, 2, 1).reshape(len(B), -1)  # equation by equation
    var = np.kron(expected, np.linalg.inv(est.X.T @ est.X))
    np.testing.assert_allclose(np.cov(vec, rowvar=False), var, atol=0.03 * np.abs(var).max())


def test_posterior_needs_enough_observations():
    Y = _data(8)
    est = estimate_var(Y, 2)
    with pytest.raises(ValueError, match="too short"):
        niw_posterior(est.X, Y[2:], p=2, name="test")


# ---------------------------------------------------------------------------
# sign_restrictions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", [80, 400])
def test_sign_restrictions_default_matches_the_reference_posterior(T):
    Y = _data(T)
    ref = _reference_draws(Y, 40_000, seed=11)
    res = sign_restrictions(Y, p=1, horizon=H, restrictions={0: [1, 1]},
                            n_draws=12_000, ci=0.90, seed=1)
    ratio = _width_ratio(res.irf_lower[:, :, 0], res.irf_upper[:, :, 0], ref, 0.05)
    assert np.all(np.abs(ratio - 1.0) < 0.12), ratio
    np.testing.assert_allclose(res.irf_median[:, :, 0], np.median(ref, axis=0), atol=0.05)


def test_rotation_only_set_is_available_and_labelled():
    """At fixed OLS estimates the h=8 band is a fraction of the posterior band."""
    Y = _data(80)
    ref = _reference_draws(Y, 40_000, seed=12)
    kw = dict(p=1, horizon=H, restrictions={0: [1, 1]}, n_draws=4000, ci=0.90, seed=1)
    fixed = sign_restrictions(Y, bayes_draws=False, **kw)
    full = sign_restrictions(Y, **kw)
    ratio = _width_ratio(fixed.irf_lower[:, :, 0], fixed.irf_upper[:, :, 0], ref, 0.05)
    assert ratio[4:].max() < 0.6
    assert full.bayes_draws is True and fixed.bayes_draws is False
    assert "posterior" in full.summary()
    assert "OLS estimate held fixed" in fixed.summary()
    # Every fixed-OLS draw reproduces the OLS covariance, so the impact set is
    # bounded by one standard deviation of each residual (|b_i| <= sqrt(S_ii)).
    sd = np.sqrt(np.diag(estimate_var(Y, 1).Sigma))
    assert np.all(fixed.irf_upper[0, :, 0] <= sd)


def test_bands_narrow_with_the_sample_towards_the_identified_set():
    """Estimation uncertainty vanishes as T grows; the identified set does not.

    With known parameters the 90% band is the 5th to 95th percentile of the
    response over admissible rotations, computed here by a scan over the angle.
    The posterior band must start well above that width and fall to it. The
    rotation-only band has no estimation part: it is not wider in the short
    sample. Roots of 0.9 and 0.8 keep the h=8 response away from zero.
    """
    A = np.array([[0.9, 0.05], [0.0, 0.8]])

    def data(T: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        Y = np.zeros((T + 100, 2))
        for t in range(1, T + 100):
            Y[t] = A @ Y[t - 1] + B0 @ rng.standard_normal(2)
        return Y[100:]

    angle = np.linspace(0.0, 2.0 * np.pi, 100_001)
    impact = np.linalg.cholesky(B0 @ B0.T) @ np.stack([np.cos(angle), np.sin(angle)])
    response = (np.linalg.matrix_power(A, H) @ impact[:, impact.min(axis=0) > 0])[0]
    limit = np.ptp(np.quantile(response, [0.05, 0.95]))

    def mean_width(T: int, **mode) -> float:
        runs = (sign_restrictions(data(T, s), p=1, horizon=H, restrictions={0: [1, 1]},
                                  n_draws=1500, seed=3, **mode) for s in range(8))
        return float(np.mean([r.irf_upper[H, 0, 0] - r.irf_lower[H, 0, 0] for r in runs]))

    short, long = mean_width(100), mean_width(2400)
    assert short > 1.5 * limit
    assert long == pytest.approx(limit, rel=0.15)
    assert mean_width(100, bayes_draws=False) < limit


def test_restrictions_beyond_impact_hold_in_posterior_mode():
    Y = _data(120)
    res = sign_restrictions(Y, p=2, horizon=4, restrictions={0: [1, 0], 2: [1, 1]},
                            n_draws=3000, ci=0.98)
    assert 0 < res.n_accepted < 3000
    assert np.all(res.irf_lower[0, 0, 0] > 0)
    assert np.all(res.irf_lower[2, :, 0] > 0)


@pytest.mark.parametrize("make_seed", [
    lambda: 7, lambda: np.random.SeedSequence(7), lambda: np.random.default_rng(7)])
def test_every_seed_type_is_reproducible(make_seed):
    Y = _data(60)
    for run in (
        lambda s: sign_restrictions(Y, p=1, horizon=2, restrictions={0: [1, 1]}, n_draws=200,
                                    seed=s).irf_upper,
        lambda s: svar_sign_narrative(Y, p=1, sign_restrictions=SIGNS, horizon=2, n_draws=30,
                                      seed=s).ci_upper,
    ):
        np.testing.assert_array_equal(run(make_seed()), run(make_seed()))


def test_a_seed_sequence_is_not_consumed_by_a_call():
    """One SeedSequence object gives the same band in every call, like the integer
    it was built from. ``SeedSequence.spawn`` would advance it."""
    Y = _data(60)
    shared = np.random.SeedSequence(7)
    for run in (
        lambda s: sign_restrictions(Y, p=1, horizon=2, restrictions={0: [1, 1]}, n_draws=200,
                                    seed=s).irf_upper,
        lambda s: svar_sign_narrative(Y, p=1, sign_restrictions=SIGNS, horizon=2, n_draws=30,
                                      seed=s).ci_upper,
    ):
        first = run(shared)
        np.testing.assert_array_equal(run(shared), first)
        np.testing.assert_array_equal(run(7), first)
    assert shared.n_children_spawned == 0


def test_posterior_tolerates_badly_scaled_units():
    """A rate in decimals next to a level in thousands must not break the sampler."""
    Y = _data(150)
    scale = np.array([1e-3, 2e3])
    kw = dict(p=2, horizon=3, restrictions={0: [1, 1]}, n_draws=500, seed=4)
    plain = sign_restrictions(Y, **kw)
    scaled = sign_restrictions(Y * scale, **kw)
    np.testing.assert_allclose(
        scaled.irf_upper[:, :, 0] / scale, plain.irf_upper[:, :, 0], rtol=1e-6)


# ---------------------------------------------------------------------------
# narrative_sign_svar
# ---------------------------------------------------------------------------


def test_narrative_default_integrates_over_the_reduced_form():
    Y = _data(80)
    ref = _reference_draws(Y, 40_000, seed=13)
    res = narrative_sign_svar(Y, p=1, horizon=H, sign_matrix={0: [1, 1]}, n_draws=6000, seed=2)
    assert res.bayes_draws is True
    ratio = _width_ratio(res.irf_lower[:, :, 0], res.irf_upper[:, :, 0], ref, 0.05)
    assert np.all(np.abs(ratio - 1.0) < 0.15), ratio
    fixed = narrative_sign_svar(
        Y, p=1, horizon=H, sign_matrix={0: [1, 1]}, n_draws=2000, seed=2, bayes_draws=False)
    assert fixed.bayes_draws is False and fixed.accepted_A is None


# ---------------------------------------------------------------------------
# svar_sign_narrative
# ---------------------------------------------------------------------------

def _share_inside(res) -> np.ndarray:
    d = res.diagnostics["accepted_irf_draws"]
    return ((d >= res.ci_lower) & (d <= res.ci_upper)).mean(axis=0)


@pytest.mark.parametrize("alpha", [0.16, 0.05])
@pytest.mark.parametrize("bayes", [True, False])
def test_alpha_is_the_probability_in_each_tail(alpha, bayes):
    """alpha=0.16 is the 16th-84th percentile band, which holds 68% of the draws."""
    res = svar_sign_narrative(_data(200), p=1, sign_restrictions=SIGNS, horizon=4,
                              n_draws=500, alpha=alpha, bayes_draws=bayes)
    share = _share_inside(res)
    np.testing.assert_allclose(share, 1.0 - 2.0 * alpha, atol=0.006)
    d = res.diagnostics["accepted_irf_draws"]
    np.testing.assert_allclose(res.ci_lower, np.percentile(d, 100 * alpha, axis=0), rtol=1e-12)
    np.testing.assert_allclose(res.ci_upper, np.percentile(d, 100 - 100 * alpha, axis=0), rtol=1e-12)
    assert res.metadata["band_coverage"] == pytest.approx(1.0 - 2.0 * alpha)


def test_default_alpha_is_a_68_percent_band():
    res = svar_sign_narrative(_data(200), p=1, sign_restrictions=SIGNS, horizon=2, n_draws=400)
    np.testing.assert_allclose(_share_inside(res), 0.68, atol=0.006)


@pytest.mark.parametrize("alpha", [0.0, 0.5, 0.9])
def test_alpha_outside_a_single_tail_is_refused(alpha):
    with pytest.raises(ValueError, match="each tail"):
        svar_sign_narrative(_data(100), p=1, sign_restrictions=SIGNS, alpha=alpha)


def test_comparison_tables_label_the_band_with_its_content():
    """``compare_irfs`` must report 68% for the default band, not ``1 - alpha``."""
    from puremacro.reports import compare_irfs

    res = svar_sign_narrative(_data(150), p=1, sign_restrictions=SIGNS, horizon=2, n_draws=100)
    table = compare_irfs({"signs": res}, target="y0", shock="y0")
    np.testing.assert_allclose(table.table["ci_level"], 0.68)


def test_svar_sign_narrative_band_matches_the_reference_posterior():
    Y = _data(80)
    ref = _reference_draws(Y, 40_000, seed=14)
    res = svar_sign_narrative(Y, p=1, sign_restrictions=SIGNS, horizon=H,
                              n_draws=3000, max_trials=40_000, alpha=0.16)
    ratio = _width_ratio(res.ci_lower[:, :, 0], res.ci_upper[:, :, 0], ref, 0.16)
    assert np.all(np.abs(ratio - 1.0) < 0.12), ratio


def test_svar_sign_narrative_objects_are_coherent_in_posterior_mode():
    """Each accepted draw is one VAR: B0 B0' is its own covariance, its IRF uses
    its own coefficients, and every restriction holds for its own shocks."""
    Y = _data(150)
    narrative = [("shock_sign", 0, 40, 1), ("hd_dominance", 0, 60, 0)]
    res = svar_sign_narrative(Y, p=1, sign_restrictions=SIGNS, narrative_restrictions=narrative,
                              horizon=4, n_draws=60)
    d = res.diagnostics
    X = np.column_stack([np.ones(len(Y) - 1), Y[:-1]])
    for B, A, c, path in zip(d["accepted_B0_draws"], d["accepted_A_draws"],
                             d["accepted_c_draws"], d["accepted_irf_draws"]):
        np.testing.assert_allclose(irf([A[0]], B, 4), path, atol=1e-10)
        assert np.all(B[:, 0] > 0)
        u = Y[1:] - X @ np.vstack([c, A[0].T])
        eps = np.linalg.solve(B, u.T).T
        assert eps[40, 0] > 0
        contrib = np.abs(B[0] * eps[60])
        assert contrib[0] >= contrib[1]
    # The representative draw is internally consistent and is not the OLS fit.
    np.testing.assert_allclose(res.B0 @ res.B0.T, res.Sigma, rtol=1e-10)
    assert not np.allclose(res.A_list[0], estimate_var(Y, 1).A_list[0])
    k = d["median_target_index"]
    np.testing.assert_array_equal(res.A_list[0], d["accepted_A_draws"][k][0])
    np.testing.assert_allclose(irf(res.A_list, res.B0, 4), d["accepted_irf_draws"][k], atol=1e-10)


def test_identified_set_bounds_are_the_rotation_set_at_the_ols_estimate():
    """``gk_lower``/``gk_upper`` do not depend on the band mode, and at impact
    they stay inside the exact set for two variables, computed here by a scan
    over the rotation angle."""
    Y = _data(200)
    kw = dict(p=1, sign_restrictions=SIGNS, horizon=H, n_draws=2000, max_trials=20_000)
    post = svar_sign_narrative(Y, **kw)
    fixed = svar_sign_narrative(Y, bayes_draws=False, **kw)
    np.testing.assert_array_equal(post.gk_lower, fixed.gk_lower)
    np.testing.assert_array_equal(post.gk_upper, fixed.gk_upper)

    est = estimate_var(Y, 1)
    P = np.linalg.cholesky(est.resid.T @ est.resid / len(est.resid))
    angle = np.linspace(0, 2 * np.pi, 200_001)
    impact = P @ np.stack([np.cos(angle), np.sin(angle)])
    ok = impact.min(axis=0) > 0
    paths = np.stack([np.linalg.matrix_power(est.A_list[0], h) @ impact[:, ok] for h in range(H + 1)])
    lo, hi = paths.min(axis=2), paths.max(axis=2)
    assert np.all(post.gk_lower[:, :, 0] >= lo - 1e-9) and np.all(post.gk_upper[:, :, 0] <= hi + 1e-9)
    np.testing.assert_allclose(post.gk_upper[:, :, 0] - post.gk_lower[:, :, 0], hi - lo, rtol=0.02)


@pytest.mark.slow
def test_monte_carlo_coverage_at_medium_horizons():
    """The 90% posterior band covers the true response; the rotation-only set does not.

    The truth lies inside the identified set at every horizon, so a posterior
    band must cover it at least about as often as its nominal level.
    """
    reps, T = 200, 120
    truth = np.stack([np.linalg.matrix_power(A1, h) @ B0[:, 0] for h in range(H + 1)])
    hits = {True: np.zeros((H + 1, 2)), False: np.zeros((H + 1, 2))}
    for r in range(reps):
        Y = _data(T, 1000 + r)
        for mode, acc in hits.items():
            res = sign_restrictions(Y, p=1, horizon=H, restrictions={0: [1, 1]},
                                    n_draws=1000, ci=0.90, seed=r, bayes_draws=mode)
            acc += (res.irf_lower[:, :, 0] <= truth) & (truth <= res.irf_upper[:, :, 0])
    assert hits[True].min() / reps > 0.82
    assert hits[False][4:].min() / reps < 0.60
