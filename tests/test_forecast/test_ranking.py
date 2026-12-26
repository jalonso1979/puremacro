"""Independent checks of paired time-block inference and projected rank bounds."""
from itertools import combinations, product

import numpy as np
import pandas as pd
import pytest

from puremacro.forecast import ForecastRankingResult, forecast_rankings


def _panel(t=5):
    times = pd.period_range("2018Q1", periods=t, freq="Q")
    idx = pd.MultiIndex.from_product([times, ["CA", "MX"]], names=["time", "country"])
    return pd.DataFrame(np.random.default_rng(53).normal(size=(len(idx), 3)),
                        columns=["RW", "VAR", "AR"], index=idx)


@pytest.mark.parametrize("length", [2, 3])
def test_exact_scale_and_monte_carlo_maximum(length):
    # Directly enumerate all 5^ceil(5/L) paths. Each chosen date brings
    # both countries and all three models, even in a truncated final block.
    panel = _panel()
    n, draws, alpha = 5, 399, .1
    result = forecast_rankings(panel, block_length=length, n_boot=draws, alpha=alpha, seed=9)
    cube = panel.to_numpy().reshape(n, 2, 3)
    pairs = list(combinations(range(3), 2))
    starts = (n + length - 1) // length

    def gaps(rows):
        avg = cube[rows].mean(axis=(0, 1))
        return np.array([avg[a] - avg[b] for a, b in pairs])

    def sample(blocks):
        rows = [(s + k) % n for s in blocks for k in range(length)]
        return gaps(rows[:n])

    delta = gaps(list(range(n)))
    exact = np.array([sample(s) for s in product(range(n), repeat=starts)])
    error = exact.std(axis=0)
    np.testing.assert_allclose(exact.mean(axis=0), delta)
    rng = np.random.default_rng(9)
    boot = np.array([sample(rng.integers(n, size=starts)) for _ in range(draws)])
    max_t = np.max(np.abs(boot - delta) / error, axis=1)
    critical = sorted(max_t)[359]  # One-based ceil((399 + 1) * .9)
    p = [(1 + np.sum(max_t >= abs(d / se))) / 400 for d, se in zip(delta, error)]
    table = result.pairwise
    assert list(table.index) == list(combinations(panel.columns, 2))
    assert table.estimable.all()
    assert result.critical_value == pytest.approx(critical, rel=1e-12)
    np.testing.assert_allclose(table.difference, delta)
    np.testing.assert_allclose(table.std_error, error)
    np.testing.assert_allclose(table.lower, delta - critical * error)
    np.testing.assert_allclose(table.upper, delta + critical * error)
    np.testing.assert_allclose(table.p_adjusted, p)
    assert (result.n_periods, result.n_countries) == (5, 2)
    assert (result.block_length, result.n_boot, result.alpha, result.seed) == (length, 399, .1, 9)


def test_rank_uses_paired_gaps_when_large_mean_losses_round_to_a_tie():
    # Half a unit in the last place is too small for a displayed mean.
    tiny = np.spacing(1e14)
    panel = pd.DataFrame({"worse": [1e14, 1e14 + tiny] * 32, "best": [1e14] * 64})
    result = forecast_rankings(panel, block_length=1)
    assert result.ranks.mean_loss.nunique() == 1
    assert result.ranks.loc["worse", "rank"] == 2
    assert result.ranks.loc["best", "rank"] == 1
    assert result.ranks.index.tolist() == ["best", "worse"]
    assert result.pairwise.difference.iloc[0] == tiny / 2
    assert result.ranks.loc["worse", "rank_low"] == 2


def test_reordering_and_country_replication_preserve_inference():
    panel = _panel(12)
    original = forecast_rankings(panel, block_length=4)
    shuffled = forecast_rankings(panel.sample(frac=1, random_state=2), block_length=4)
    aggregated = forecast_rankings(panel.groupby(level=0).mean(), block_length=4)
    pd.testing.assert_frame_equal(original.ranks, shuffled.ranks)
    pd.testing.assert_frame_equal(original.pairwise, shuffled.pairwise)
    pd.testing.assert_frame_equal(original.pairwise, aggregated.pairwise)
    pd.testing.assert_frame_equal(original.ranks, aggregated.ranks)
    assert aggregated.n_countries == 1
    assert original.n_periods == aggregated.n_periods
    assert original.seed == 0


def test_identical_scores_ties_and_projected_bounds():
    panel = _panel(40).groupby(level=0).mean()
    panel["AR"] = panel["RW"]
    panel["VAR"] += 5
    r = forecast_rankings(panel, block_length=3)
    assert isinstance(r, ForecastRankingResult)
    assert list(r.ranks.columns) == ["mean_loss", "rank", "rank_low", "rank_high"]
    np.testing.assert_allclose(r.ranks.mean_loss, panel.mean().sort_values())
    assert r.ranks.index.tolist() == ["RW", "AR", "VAR"]
    assert r.ranks["rank"].tolist() == [1, 1, 3]
    assert r.ranks.rank_low.tolist() == [1, 1, 3]
    assert r.ranks.rank_high.tolist() == [2, 2, 3]
    assert r.pairwise.loc[("RW", "VAR"), "upper"] < 0
    assert r.pairwise.loc[("VAR", "AR"), "lower"] > 0
    assert r.pairwise.loc[("RW", "VAR"), "p_adjusted"] == 1 / 2000
    tied = r.pairwise.loc[("RW", "AR")]
    assert not tied.estimable and np.isnan(tied.p_adjusted)
    assert (tied.lower, tied.upper) == (-np.inf, np.inf)


def test_constant_and_periodic_gaps_are_uninformative():
    # A period-two gap can vary while every two-period block sum is identical.
    panel = pd.DataFrame({"a": [1, 3] * 6, "b": [2] * 12, "c": [4] * 12})
    result = forecast_rankings(panel, block_length=2)
    assert not result.pairwise.estimable.any()
    assert result.pairwise.p_adjusted.isna().all()
    assert np.isnan(result.critical_value)
    assert result.ranks["rank"].tolist() == [1, 1, 3]
    assert result.ranks.rank_low.eq(1).all()
    assert result.ranks.rank_high.eq(3).all()
    assert result.pairwise.loc[("b", "c"), "difference"] == -2
    assert forecast_rankings(panel, block_length=1).pairwise.loc[("a", "b"), "estimable"]


def test_count_bootstrap_ties_in_upper_tail():
    # A sample with exactly zero or two ones ties the observed statistic.
    data = pd.DataFrame({"a": [1, 0, 0, 0], "b": [0] * 4})
    result = forecast_rankings(data, block_length=1, n_boot=199)
    counts = (np.random.default_rng(0).integers(4, size=(199, 4)) == 0).sum(axis=1)
    assert result.pairwise.p_adjusted.iloc[0] == (1 + np.sum(counts != 1)) / 200


def test_rescale_and_permute_models():
    panel = _panel(20)
    ref = forecast_rankings(panel, block_length=4)
    scaled = forecast_rankings(panel.iloc[:, ::-1] * 1e-180, block_length=4)
    assert ref.critical_value == pytest.approx(scaled.critical_value)
    for (a, b), row in ref.pairwise.iterrows():
        other = scaled.pairwise.loc[(b, a)]
        np.testing.assert_allclose([row.lower, row.upper], -np.array([other.upper, other.lower]) / 1e-180)
        assert row.p_adjusted == other.p_adjusted


def test_exports_and_plot():
    import matplotlib.pyplot as plt

    result = forecast_rankings(_panel(), block_length=2)
    assert "Nominal" in result.summary() and "seed 0" in result.summary()
    pd.testing.assert_frame_equal(result.to_frame(), result.ranks.reset_index())
    for text in (result.summary(), result.to_latex(), result.to_typst(), result.to_markdown()):
        assert "RW" in text and "VAR" in text
    fig = result.plot()
    assert result.plot(ax=fig.axes[0]) is fig.axes[0]
    plt.close(fig)


@pytest.mark.parametrize("index", [
    pd.period_range("2020Q1", periods=6, freq="Q").delete(2),
    pd.date_range("2020-01-01", periods=6, freq="MS").delete(2),
    [0, 1, 2, 4, 5], [1, 2, 2, 3, 4], [1, 2, None, 3, 4], list("abcde"),
])
def test_missing_periods_or_invalid_labels(index):
    with pytest.raises(ValueError):
        forecast_rankings(_panel().groupby(level=0).mean().set_axis(index), block_length=2)


def test_invalid_panels():
    panel = _panel()
    for invalid in (
        panel.iloc[:-1], panel.iloc[:4], panel.iloc[:, :1], panel.assign(AR=np.inf),
        panel.assign(RW=np.nan), panel.assign(AR=True), panel.assign(AR="1"),
        panel.set_axis(["x", "x", "y"], axis=1), panel.set_axis(["x", " ", "y"], axis=1),
        pd.concat([panel, panel]), pd.concat([panel], keys=["extra"]),
        panel.rename(index={"MX": None}, level=1),
    ):
        with pytest.raises(ValueError):
            forecast_rankings(invalid, block_length=2)
    with pytest.raises(TypeError):
        forecast_rankings(panel.to_numpy(), block_length=2)


@pytest.mark.parametrize("kwargs", [
    {"block_length": 0}, {"block_length": 5}, {"block_length": 1.5},
    {"n_boot": True}, {"n_boot": 10}, {"alpha": .0001}, {"alpha": 1.0},
    {"alpha": np.nan}, {"seed": -2}, {"seed": 1.0},
])
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        forecast_rankings(_panel(), **{"block_length": 2, **kwargs})


def test_coverage_experiment_reproducibility_and_independent_panel_counts():
    from tools.reference_validation.validate_forecast_rankings import summarize, trial

    baseline = trial(64, replication=7, draws=99)
    assert trial(64, replication=7, draws=99) == baseline
    assert [r["block_length"] for r in baseline] == [1, 4, 8]
    other = trial(64, replication=8, draws=99)
    for i, row in enumerate(baseline):
        # Exercise the summary with two known independent binary outcomes.
        row["joint_difference_coverage"] = True
        other[i]["joint_difference_coverage"] = i == 0
    result = summarize(pd.DataFrame(baseline + other))
    assert result.panels.tolist() == [2, 2, 2]
    np.testing.assert_allclose(result.joint_difference_coverage, [1., .5, .5])
    np.testing.assert_allclose(result.joint_difference_coverage_mcse, [0., .5, .5])
