"""Independent checks of fair and empirical ensemble CRPS."""
import numpy as np
import pytest

from puremacro.forecast import crps_ensemble as fair_crps
from puremacro.nowcast import crps_ensemble as empirical_crps


@pytest.mark.parametrize("members", [1, 2, 3, 8, 31])
@pytest.mark.parametrize("shift", [0.0, 1e12])
def test_matches_pairwise_definition(members, shift):
    rng = np.random.default_rng(712)
    draws = shift + rng.normal(size=(9, members))
    draws[0, :] = shift
    draws[1, ::2] = shift + 1.0
    y = shift + np.linspace(-3.0, 3.0, len(draws))
    draws.setflags(write=False)
    error = np.mean(np.abs(draws - y[:, None]), axis=1)
    distances = np.abs(draws[:, :, None] - draws[:, None, :]).sum(axis=(1, 2))
    fair = error - distances / (2 * members * (members - 1)) if members > 1 else error
    empirical = error - distances / (2 * members**2)
    np.testing.assert_allclose(fair_crps(y, draws), fair, atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(empirical_crps(y, draws), empirical, atol=1e-14, rtol=1e-14)


def test_large_uniform_grid():
    # The sum of distances over unordered pairs on {0, ..., M-1} is
    # sum_{d=1}^{M-1} d*(M-d) = M*(M**2-1)/6.
    m = 100_000
    draws = np.arange(m, dtype=float)[None, ::-1]
    y = np.array([0.0])
    mae = (m - 1) / 2
    np.testing.assert_allclose(fair_crps(y, draws), [mae - (m + 1) / 6], rtol=1e-13)
    np.testing.assert_allclose(
        empirical_crps(y, draws), [mae - (m**2 - 1) / (6 * m)], rtol=1e-13
    )


def test_two_draws_distinguish_fair_from_empirical():
    y = np.array([1.0])
    x = np.array([[0.0, 2.0]])
    np.testing.assert_array_equal(fair_crps(y=y, samples=x), [0.0])
    np.testing.assert_array_equal(empirical_crps(realised=y, ensemble=x), [0.5])


@pytest.mark.parametrize("score", [fair_crps, empirical_crps])
def test_nan_is_local_to_its_row(score):
    draws = np.array([[1.0, 1.0], [0.0, np.nan], [2.0, 2.0]])
    y = np.array([[np.nan], [1.0], [1.0]])
    np.testing.assert_array_equal(score(y, draws), [np.nan, np.nan, 1.0])


@pytest.mark.parametrize("score", [fair_crps, empirical_crps])
@pytest.mark.parametrize(
    "outcomes, draws",
    [
        (np.zeros(1), np.ones((2, 3))),
        (np.zeros(3), np.ones((2, 3))),
        (np.zeros((2, 2)), np.ones((4, 3))),
        (np.zeros(2), np.ones(2)),
        (np.zeros(2), np.ones((2, 0))),
        (np.zeros(0), np.ones((0, 2))),
    ],
)
def test_invalid_shapes(score, outcomes, draws):
    with pytest.raises(ValueError):
        score(outcomes, draws)


def test_fair_score_survives_near_cancellation():
    # For y = 0 and ordered draws (0, 1, b) with b > 1, the fair score
    # is (1 + b)/3 - (1 + b + b - 1)/6 = 1/3, even for very large b.
    draws = np.array([[0.0, 1.0, 1e18]])
    np.testing.assert_allclose(fair_crps(np.array([0.0]), draws), [1.0 / 3])


def test_finite_weighted_score_when_one_raw_distance_exceeds_float_range():
    # Opposite endpoints are 2e308 apart. The fair coefficient on that gap
    # vanishes, while the empirical coefficient is 1/4.
    y = np.array([1e308, -1e308])
    x = np.array([[-1e308, 1e308], [-1e308, 1e308]])
    np.testing.assert_array_equal(fair_crps(y, x), [0., 0.])
    np.testing.assert_allclose(empirical_crps(y, x), [5e307, 5e307])
