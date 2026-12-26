"""Independent checks of studentized circular-block forecast comparisons."""
from itertools import combinations, product

import numpy as np
import pandas as pd
import pytest

from puremacro.forecast import forecast_rankings


def _losses():
    # Five dates, two countries, three forecasts. Keep the gaps integral
    # until division by the number of observations in the reference below.
    index = pd.MultiIndex.from_product([range(5), ["CA", "MX"]])
    return pd.DataFrame([
        [7, 4, 6], [8, 3, 9],
        [3, 9, 12], [5, 10, 13],
        [6, 4, 18], [9, 6, 20],
        [8, 7, 9], [6, 8, 15],
        [5, 7, 11], [2, 8, 17],
    ], index=index, columns=["a", "b", "c"])


@pytest.mark.parametrize("length", [2, 3])
def test_resample_se_by_exhaustive_inner_enumeration(length):
    losses = _losses()
    result = forecast_rankings(losses, block_length=length, seed=82, n_boot=199,
                               alpha=.1, studentization="resample")
    n, blocks = 5, 3 if length == 2 else 2
    pairs = list(combinations(losses.columns, 2))
    by_date = losses.groupby(level=0).sum()
    gaps = np.column_stack([by_date[a] - by_date[b] for a, b in pairs])

    def positions(starts):
        return [(s + j) % n for s in starts for j in range(length)][:n]

    # Each possible vector of inner starts has the same probability.
    # Explicitly include the last short block (one or two dates).
    inner = np.array([positions(s) for s in product(range(n), repeat=blocks)])

    def exact_se(sample):
        totals = sample[inner].sum(axis=1)
        return totals.std(axis=0, ddof=0) / len(losses)

    delta = gaps.sum(axis=0) / len(losses)
    se = exact_se(gaps)
    outer = np.random.default_rng(82).integers(n, size=(199, blocks))
    assert positions(outer[0]) == ([3, 4, 4, 0, 3] if length == 2 else [3, 4, 0, 4, 0])
    maxima = []
    for starts in outer:
        sample = gaps[positions(starts)]
        draw_se = exact_se(sample)
        assert (draw_se > 0).all()
        deviation = sample.sum(axis=0) / len(losses) - delta
        maxima.append(np.max(np.abs(deviation) / draw_se))

    critical = sorted(maxima)[179]  # ceil((199 + 1) * .9), one-based
    p = [(1 + sum(t >= observed - 1e-12 for t in maxima)) / 200
         for observed in np.abs(delta) / se]
    table = result.pairwise
    assert result.studentization == "resample" and result.n_degenerate_draws == 0
    assert result.critical_value == pytest.approx(critical, rel=1e-12)
    assert list(table.index) == pairs
    np.testing.assert_allclose(table.difference, delta)
    np.testing.assert_allclose(table.std_error, se)
    np.testing.assert_allclose(table.lower, delta - critical * se)
    np.testing.assert_allclose(table.upper, delta + critical * se)
    np.testing.assert_array_equal(table.p_adjusted, p)
    # The b/c ordering is resolved only with length two.
    assert (result.ranks.loc["b", "rank_high"], result.ranks.loc["c", "rank_low"]) == (
        (2, 3) if length == 2 else (3, 2)
    )


@pytest.mark.parametrize("jitter", [0., np.finfo(float).eps])
def test_singular_draw_retained_for_whole_family(jitter):
    losses = pd.DataFrame({
        "base": [0.] * 4, "rare": [1., 0., jitter, 2 * jitter],
        "distant": [1000., 1001., 1004., 1008.], "constant": [2000.] * 4,
    })
    starts = np.random.default_rng(2).integers(4, size=(199, 4))
    # The rare gap has unresolved variance iff all dates are the event,
    # or none are. The original base/constant pair must not count.
    counts = (starts == 0).sum(axis=1)
    singular = np.count_nonzero((counts == 0) | (counts == 4))
    assert 10 < singular < 80
    for alpha in (.05, .4):
        result = forecast_rankings(losses, block_length=1, seed=2, n_boot=199,
                                   alpha=alpha, studentization="resample")
        table = result.pairwise
        assert result.n_degenerate_draws == singular
        assert not table.loc[("base", "constant"), "estimable"]
        assert np.isnan(table.loc[("base", "constant"), "p_adjusted"])
        # Only the infinite maxima can reach this large observed statistic.
        assert table.loc[("base", "distant"), "p_adjusted"] == (1 + singular) / 200
        if alpha == .05:
            assert np.isposinf(result.critical_value)
            assert np.isneginf(table.lower).all() and np.isposinf(table.upper).all()
            assert result.ranks.rank_low.eq(1).all() and result.ranks.rank_high.eq(4).all()
        else:
            assert np.isfinite(result.critical_value)
            assert table.loc[("base", "distant"), "upper"] < 0


def test_zero_over_zero_periodic_draw_is_not_dropped():
    # Three identical starts generate a period-two sample with zero block
    # variance. Even starts also reproduce the original mean exactly.
    losses = pd.DataFrame({"a": [0, 7, 1, 6, 2, 5], "b": [0] * 6})
    starts = np.random.default_rng(3).integers(6, size=(299, 3))
    periodic = np.all(starts == starts[:, :1], axis=1)
    assert (periodic & (starts[:, 0] % 2 == 0)).any()
    result = forecast_rankings(losses, block_length=2, seed=3, n_boot=299,
                               alpha=.1, studentization="resample")
    assert result.n_degenerate_draws == periodic.sum()
    assert np.isfinite(result.critical_value)


def test_no_estimable_pairs_generate_no_draws():
    losses = pd.DataFrame({"a": [0, 7] * 3, "b": [0] * 6})
    result = forecast_rankings(losses, block_length=2, studentization="resample")
    assert result.n_degenerate_draws == 0 and np.isnan(result.critical_value)
    assert result.pairwise.p_adjusted.isna().all()
    assert result.ranks.rank_low.eq(1).all() and result.ranks.rank_high.eq(2).all()


@pytest.mark.parametrize("factor", [1e-180, 1e180])
def test_resampling_preserves_scale_and_permutation_equivariance(factor):
    losses = _losses()
    options = dict(block_length=3, studentization="resample", seed=82, n_boot=199, alpha=.1)
    ref = forecast_rankings(losses, **options)
    alt = forecast_rankings(factor * losses.iloc[::-1, ::-1], **options)
    assert ref.critical_value == pytest.approx(alt.critical_value)
    assert ref.n_degenerate_draws == alt.n_degenerate_draws
    columns = ["rank", "rank_low", "rank_high"]
    pd.testing.assert_frame_equal(ref.ranks[columns], alt.ranks[columns])
    for (a, b), row in ref.pairwise.iterrows():
        other = alt.pairwise.loc[(b, a)]
        np.testing.assert_allclose(
            [row.difference, row.std_error, row.lower, row.upper],
            np.array([-other.difference, other.std_error, -other.upper, -other.lower]) / factor,
        )
        assert row.p_adjusted == other.p_adjusted


def test_original_scale_is_default():
    default = forecast_rankings(_losses(), block_length=2)
    explicit = forecast_rankings(_losses(), block_length=2, studentization="fixed")
    assert default.studentization == "fixed" and default.n_degenerate_draws == 0
    pd.testing.assert_frame_equal(default.pairwise, explicit.pairwise)
    pd.testing.assert_frame_equal(default.ranks, explicit.ranks)


@pytest.mark.parametrize("invalid", ["draw", "resampled", None, True, ["fixed"]])
def test_reject_unknown_studentization(invalid):
    with pytest.raises(ValueError, match="studentization"):
        forecast_rankings(_losses(), block_length=2, studentization=invalid)
