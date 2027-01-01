"""Offline checks of the empirical driver without redistributing returns."""
import numpy as np
import pandas as pd

from tools.reference_validation import conditional_portfolio as driver


def test_report_counts_exact_endpoints_and_omits_undefined_optima():
    fits = pd.DataFrame({
        "shrinkage": [0., 1e-14, .2, 1., 1.],
        "unconstrained": [-.3, 1e-14, .2, 1.4, None],
        "slope": [.6, -2e-14, -.4, -2.8, 0.],
        "effective_n": [7., 10., 20., 15., 18.],
        "degenerate": [False, False, False, False, True],
    })
    stats = driver.fit_statistics(fits)
    assert stats["zero_equal_weight_share_count"] == 1
    assert stats["full_equal_weight_share_count"] == 2
    assert stats["minimum_unconstrained_share"] == -.3
    assert stats["maximum_unconstrained_share"] == 1.4
    assert stats["degenerate_fits"] == 1
    assert driver.fit_statistics(fits.iloc[-1:])["maximum_unconstrained_share"] is None


def test_paired_bootstrap_uses_common_blocks_and_fractional_loss(monkeypatch):
    monkeypatch.setattr(driver, "DRAWS", 75)
    dates = pd.date_range("2000-01-01", periods=37, freq="MS")
    net = pd.DataFrame(np.random.default_rng(8).normal(0., .03, (37, 2)),
                       index=dates, columns=[driver.CONDITIONAL, driver.EQUAL])
    intervals = driver.paired_intervals(net)[driver.EQUAL]
    paired = driver.ap.compare_expected_shortfall(
        net[[driver.CONDITIONAL]], net[driver.EQUAL], alpha=driver.ALPHA,
        n_boot=driver.DRAWS, block_length=driver.BLOCK, seed=driver.SEED,
    )
    expected = paired.loc[driver.CONDITIONAL]
    for endpoint in ("lower", "upper"):
        np.testing.assert_allclose(intervals["net_monthly_es_10pct"][endpoint], expected[endpoint])
    # Compute the same annual variance and compounded return differences
    # with one pair of calendar paths at a time.
    rng = np.random.default_rng(driver.SEED)
    differences = []
    for _ in range(driver.DRAWS):
        starts = rng.integers(len(net), size=4)
        ids = [(s + offset) % len(net) for s in starts for offset in range(driver.BLOCK)]
        a, b = net.to_numpy()[ids[:len(net)]].T
        differences.append([12 * (a.var(ddof=1) - b.var(ddof=1)),
                            (1 + a).prod() ** (12 / len(net)) - (1 + b).prod() ** (12 / len(net))])
    for i, key in enumerate(("net_annual_variance", "net_cagr")):
        np.testing.assert_allclose([intervals[key]["lower"], intervals[key]["upper"]],
                                   np.quantile(differences, [.025, .975], axis=0)[:, i])


def test_matured_training_calendar_and_failed_candidate_is_visible(monkeypatch):
    dates = driver.DECISIONS[:2]
    monkeypatch.setattr(driver, "DECISIONS", dates)
    months = pd.period_range(driver.FIRST - driver.WINDOW + 1, dates[-1], freq="M")
    panel = pd.DataFrame(np.random.default_rng(7).normal(0., .03, (len(months), 10)),
                         index=months.to_timestamp("M"), columns=list("ABCDEFGHIJ"))
    seen = []

    def candidate(train):
        assert len(train) == driver.WINDOW
        seen.append(train.index[-1].to_period("M"))
        if seen[-1] == dates[-1]:
            raise RuntimeError("test refusal")
        return pd.Series([.2] * 5 + [0.] * 5, index=train.columns)

    monkeypatch.setattr(driver.reference, "minimum_variance", candidate)
    targets, fits, errors = driver.build_targets(panel)
    assert seen[0] == pd.Period("1979-08", "M") and seen[-1] == pd.Period("1990-02", "M")
    assert len(seen) == len(set(seen))  # Each training portfolio was fit once.
    assert fits.decision.dt.to_period("M").eq(dates[0]).all() and len(fits) == 2
    assert any(e["method"] == driver.GMV and e["error"] == "test refusal" for e in errors)
    for key in (driver.GMV, driver.HALF, driver.UNCONDITIONAL, driver.CONDITIONAL):
        assert targets[key].iloc[0].notna().all() and targets[key].iloc[-1].isna().all()
