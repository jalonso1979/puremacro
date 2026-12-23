"""Tests for puremacro.hfi.jk2020."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from puremacro.hfi._results import JKResult
from puremacro.hfi.jk2020 import jk_poor_man


def test_jk_poor_man_separates_by_sign():
    rate = np.array([+0.10, -0.05, +0.20, +0.03])
    asset = np.array([-1.0, +0.5, +1.5, -0.4])
    # idx 0: rate>0, asset<0 → MP
    # idx 1: rate<0, asset>0 → MP
    # idx 2: rate>0, asset>0 → info
    # idx 3: rate>0, asset<0 → MP
    res = jk_poor_man(rate, asset)
    assert isinstance(res, JKResult)
    assert res.method == "poor_man"
    np.testing.assert_array_equal(res.mp_shock, [+0.10, -0.05, 0.0, +0.03])
    np.testing.assert_array_equal(res.info_shock, [0.0, 0.0, +0.20, 0.0])


def test_jk_poor_man_zero_rate_zero_shock():
    """Zero rate surprise → no shock attribution either way."""
    rate = np.array([0.0, 0.5, 0.0])
    asset = np.array([1.0, 1.0, -1.0])
    res = jk_poor_man(rate, asset)
    np.testing.assert_array_equal(res.mp_shock, [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(res.info_shock, [0.0, 0.5, 0.0])


def test_jk_poor_man_orthogonality_in_support():
    """At every t, exactly one of (mp, info) is non-zero (or both zero)."""
    rng = np.random.default_rng(0)
    rate = rng.standard_normal(50)
    asset = rng.standard_normal(50)
    res = jk_poor_man(rate, asset)
    both_nonzero = (res.mp_shock != 0) & (res.info_shock != 0)
    assert not both_nonzero.any()


from puremacro.hfi.jk2020 import jk_median_target


def test_jk_median_target_returns_orthogonal_rotation():
    rng = np.random.default_rng(0)
    T = 200
    rate = rng.standard_normal(T)
    asset = rng.standard_normal(T)
    res = jk_median_target(rate, asset, n_rotations=2000, seed=0)
    assert res.rotation is not None
    np.testing.assert_allclose(res.rotation @ res.rotation.T, np.eye(2), atol=1e-8)
    assert res.n_admissible > 0


def test_jk_median_target_method_label():
    rng = np.random.default_rng(1)
    res = jk_median_target(rng.standard_normal(100), rng.standard_normal(100),
                           n_rotations=500, seed=0)
    assert res.method == "median_target"


def test_jk_median_target_perfect_negative_correlation_attributes_to_mp():
    """When (rate, asset) are perfectly negatively correlated, the data look
    purely monetary-policy: the info shock should have small variance relative
    to mp."""
    rng = np.random.default_rng(2)
    T = 300
    factor = rng.standard_normal(T)
    rate = factor                # rate up
    asset = -factor              # asset down
    res = jk_median_target(rate, asset, n_rotations=2000, seed=0)
    assert np.var(res.mp_shock) > 5 * np.var(res.info_shock)


def test_jk_median_target_perfect_positive_correlation_attributes_to_info():
    """Symmetric case: rate up + asset up → information shock dominates."""
    rng = np.random.default_rng(3)
    T = 300
    factor = rng.standard_normal(T)
    rate = factor
    asset = factor
    res = jk_median_target(rate, asset, n_rotations=2000, seed=0)
    assert np.var(res.info_shock) > 5 * np.var(res.mp_shock)


# ---------------------------------------------------------------------------
# The median rotation against independent references
# ---------------------------------------------------------------------------

_PUBLISHED = Path(__file__).resolve().parents[1] / "fixtures" / "hfi" / "jk2020_fed_announcements.csv"


def test_jk_median_target_reproduces_the_authors_published_shocks():
    """329 FOMC announcements, 1990-2026, decomposed by the authors' Matlab code.

    Source, licence and column definitions: tests/fixtures/hfi/SOURCES.md. The
    file rounds to 8 decimals, hence the tolerance.
    """
    data = pd.read_csv(_PUBLISHED).dropna()
    assert len(data) == 329
    res = jk_median_target(data["pc1"], data["SP500"])
    np.testing.assert_allclose(res.mp_shock, data["MP_median"], atol=1e-8)
    np.testing.assert_allclose(res.info_shock, data["CBI_median"], atol=1e-8)


def _two_shocks(T=400, sd_mp=0.05, sd_info=0.03, c_mp=-8.0, c_info=6.0, seed=4):
    """Exactly orthogonal shocks (pp) and the surprises they imply (pp, percent)."""
    z = np.random.default_rng(seed).standard_normal((T, 2))
    z, _ = np.linalg.qr(z)
    mp, info = np.sqrt(T) * sd_mp * z[:, 0], np.sqrt(T) * sd_info * z[:, 1]
    return mp, info, mp + info, c_mp * mp + c_info * info


def _brute_force(rate, asset, n=200_001):
    """Check every angle on a fine grid against the sign restrictions.

    Returns the shocks at the median admissible angle and the admissible share.
    """
    Q, R = np.linalg.qr(np.column_stack([rate, asset]))
    flip = np.sign(np.diag(R))
    Q, R = Q * flip, flip[:, None] * R
    a = np.linspace(0.0, 2.0 * np.pi, n)
    # Impact matrix P'R: rows are shocks, columns (rate, asset).
    on_rate = np.array([np.cos(a), np.sin(a)]) * R[0, 0]
    on_asset = np.array([np.cos(a) * R[0, 1] - np.sin(a) * R[1, 1],
                         np.sin(a) * R[0, 1] + np.cos(a) * R[1, 1]])
    ok = (on_rate > 0).all(axis=0) & (on_asset[0] < 0) & (on_asset[1] > 0)
    m = np.median(a[ok])
    P = np.array([[np.cos(m), np.sin(m)], [-np.sin(m), np.cos(m)]])
    return Q @ P @ np.diag([R[0, 0] * np.cos(m), R[0, 0] * np.sin(m)]), float(np.mean(ok))


@pytest.mark.parametrize("c_mp, c_info", [(-8.0, 6.0), (-8.0, 1.0), (-1.0, 9.0)])
def test_jk_median_target_satisfies_its_definition(c_mp, c_info):
    _, _, rate, asset = _two_shocks(c_mp=c_mp, c_info=c_info)
    res = jk_median_target(rate, asset)
    U = np.column_stack([res.mp_shock, res.info_shock])
    np.testing.assert_allclose(U.sum(axis=1), rate, atol=1e-15)
    norms = np.linalg.norm(U, axis=0)
    assert abs(U[:, 0] @ U[:, 1]) < 1e-12 * norms[0] * norms[1]
    # The asset surprise is an exact combination of the two, with the imposed signs.
    loadings, *_ = np.linalg.lstsq(U, asset, rcond=None)
    np.testing.assert_allclose(U @ loadings, asset, atol=1e-12)
    assert loadings[0] < 0 < loadings[1]
    np.testing.assert_allclose(U, _brute_force(rate, asset)[0], atol=5e-6)  # grid step 3e-5


def test_jk_median_target_does_not_depend_on_the_units_of_the_asset():
    _, _, rate, asset = _two_shocks()
    percent = jk_median_target(rate, asset)
    decimals = jk_median_target(rate, asset / 100.0)
    np.testing.assert_allclose(decimals.mp_shock, percent.mp_shock, atol=1e-15)
    basis_points = jk_median_target(100.0 * rate, asset)
    np.testing.assert_allclose(basis_points.mp_shock, 100.0 * percent.mp_shock, atol=1e-13)


def test_jk_median_target_recovers_the_truth_when_it_is_the_median():
    """Equal-variance shocks with opposite asset loadings leave rate and asset
    uncorrelated, so the arc is (0, pi/2) and its midpoint is the true rotation."""
    mp, info, rate, asset = _two_shocks(sd_mp=0.04, sd_info=0.04, c_mp=-7.0, c_info=7.0)
    res = jk_median_target(rate, asset)
    np.testing.assert_allclose(res.mp_shock, mp, atol=1e-14)
    np.testing.assert_allclose(res.info_shock, info, atol=1e-14)


def test_jk_median_target_tracks_the_truth_away_from_the_median():
    mp, info, rate, asset = _two_shocks()
    res = jk_median_target(rate, asset)
    assert np.corrcoef(res.mp_shock, mp)[0, 1] > 0.95
    assert np.corrcoef(res.info_shock, info)[0, 1] > 0.85
    assert np.std(res.mp_shock) == pytest.approx(np.std(mp), rel=0.15)


def test_jk_median_target_collinear_surprises_have_one_decomposition():
    f = np.random.default_rng(0).standard_normal(50)
    same = jk_median_target(0.05 * f, 0.60 * f)       # rate and stocks move together
    np.testing.assert_allclose(same.info_shock, 0.05 * f, atol=1e-15)
    np.testing.assert_allclose(same.mp_shock, 0.0, atol=1e-15)
    opposite = jk_median_target(0.05 * f, -0.60 * f)
    np.testing.assert_allclose(opposite.mp_shock, 0.05 * f, atol=1e-15)


def test_jk_median_target_does_not_depend_on_the_draws():
    _, _, rate, asset = _two_shocks()
    a = jk_median_target(rate, asset, n_rotations=100, seed=1)
    b = jk_median_target(rate, asset, n_rotations=20_000, seed=2)
    np.testing.assert_array_equal(a.mp_shock, b.mp_shock)
    # The count estimates the admissible share of the circle.
    assert b.n_admissible / 20_000 == pytest.approx(_brute_force(rate, asset)[1], abs=0.01)


def test_jk_missing_surprises_are_not_turned_into_zeros():
    rate = np.array([0.1, -0.05, 0.2, 0.03])
    asset = np.array([-1.0, np.nan, 1.5, -0.4])
    with pytest.raises(ValueError, match="first at position 1"):
        jk_median_target(rate, asset)
    res = jk_poor_man(rate, asset)
    np.testing.assert_array_equal(res.mp_shock, [0.1, np.nan, 0.0, 0.03])
    np.testing.assert_array_equal(res.info_shock, [0.0, np.nan, 0.2, 0.0])
    with pytest.raises(ValueError, match="zero at every announcement"):
        jk_median_target(rate, np.zeros(4))
