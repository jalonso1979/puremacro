"""Tests for puremacro.hfi.surprises."""
import numpy as np
import pandas as pd
import pytest

from puremacro.hfi.surprises import gk2015_surprise


def test_gk2015_surprise_no_scaling_at_month_start():
    """A meeting on the first day of the month (t = 0 days elapsed, all 30
    days remaining) has scaling factor T / (T - t) = 1."""
    # Default quote="rate": the inputs are futures-implied rates, in percent.
    pre = np.array([5.00])
    post = np.array([4.95])    # implied rate down 5 bp -> surprise -0.05 (easing)
    days_remaining = np.array([30])  # full month remaining
    s = gk2015_surprise(pre, post, days_remaining_in_month=days_remaining,
                        days_in_month=30)
    np.testing.assert_allclose(s, post - pre)
    # The same move quoted as CME prices (100 - rate), 95.00 -> 95.05, with
    # quote="price" is the same rate surprise.
    s_price = gk2015_surprise(100.0 - pre, 100.0 - post,
                              days_remaining_in_month=days_remaining,
                              days_in_month=30, quote="price")
    np.testing.assert_allclose(s_price, s)


def test_gk2015_surprise_scaling_at_month_end():
    """Announcement near month end → scaling factor blows up (M / (M - d) large
    when d → M-1)."""
    pre = np.array([95.0])
    post = np.array([95.05])
    days_remaining = np.array([1])
    s = gk2015_surprise(pre, post, days_remaining_in_month=days_remaining,
                        days_in_month=30)
    # scale = 30 / 1 = 30
    np.testing.assert_allclose(s, (post - pre) * 30)


def test_gk2015_surprise_vector_inputs():
    """Multiple announcements aggregated correctly."""
    pre = np.array([95.0, 96.0, 97.0])
    post = np.array([95.10, 95.95, 97.05])
    days_remaining = np.array([15, 5, 25])
    s = gk2015_surprise(pre, post, days_remaining_in_month=days_remaining,
                        days_in_month=30)
    # raw changes: 0.10, -0.05, 0.05; scales: 30/15, 30/5, 30/25 = 2, 6, 1.2
    np.testing.assert_allclose(s, np.array([0.10 * 2, -0.05 * 6, 0.05 * 1.2]))


def test_gk2015_surprise_rejects_zero_remaining():
    """days_remaining=0 would imply announcement after month end — should error."""
    with pytest.raises(ValueError):
        gk2015_surprise(np.array([95.0]), np.array([95.1]),
                        days_remaining_in_month=np.array([0]),
                        days_in_month=30)


def test_gk2015_surprise_warns_when_price_levels_passed_with_rate_quote(recwarn):
    """Passing price levels (|quote| > 50) under quote='rate' emits a UserWarning."""
    with pytest.warns(UserWarning, match="quote='price'"):
        gk2015_surprise(np.array([95.25]), np.array([95.00]),
                        days_remaining_in_month=np.array([15]),
                        days_in_month=30, quote="rate")
    recwarn.clear()
    gk2015_surprise(np.array([95.25]), np.array([95.00]),
                    days_remaining_in_month=np.array([15]),
                    days_in_month=30, quote="price")
    gk2015_surprise(np.array([4.75]), np.array([5.00]),
                    days_remaining_in_month=np.array([15]),
                    days_in_month=30, quote="rate")
    assert len(recwarn) == 0


from puremacro.hfi.surprises import ns2018_first_pc


def test_ns2018_first_pc_recovers_dominant_factor():
    """If a single latent factor drives all K contracts, the first PC should
    recover it (up to sign) and explain near-100% of variance."""
    rng = np.random.default_rng(0)
    T, K = 200, 5
    factor = rng.standard_normal(T)
    loadings = rng.uniform(0.5, 1.5, K)
    surprise_matrix = np.outer(factor, loadings) + 0.01 * rng.standard_normal((T, K))
    pc, recovered_loadings = ns2018_first_pc(surprise_matrix, scale_to_idx=0)
    # Correlation with true factor should be near ±1
    corr = np.corrcoef(pc, factor)[0, 1]
    assert abs(corr) > 0.99


def test_ns2018_first_pc_scaling_to_target_contract():
    """When ``scale_to_idx=k``, a unit of the PC should correspond to ~1 unit
    of contract k (under perfect-correlation conditions)."""
    rng = np.random.default_rng(1)
    T, K = 300, 4
    factor = rng.standard_normal(T)
    loadings = np.array([1.0, 2.0, 0.5, 1.5])
    surprise_matrix = np.outer(factor, loadings)  # noiseless, perfect correlation
    pc, recovered_loadings = ns2018_first_pc(surprise_matrix, scale_to_idx=1)
    # The PC, when multiplied by the recovered loading on contract 1, should
    # recover contract 1's series (up to the column-mean removed by SVD demeaning).
    target_centered = surprise_matrix[:, 1] - surprise_matrix[:, 1].mean()
    np.testing.assert_allclose(
        pc * recovered_loadings[1], target_centered, atol=1e-8
    )


def test_ns2018_first_pc_orthogonal_to_residual():
    """The first-PC should be orthogonal to the residual signal (X - pc·loadings')."""
    rng = np.random.default_rng(2)
    surprise_matrix = rng.standard_normal((150, 4))
    pc, loadings = ns2018_first_pc(surprise_matrix, scale_to_idx=0)
    residual = surprise_matrix - np.outer(pc, loadings)
    np.testing.assert_allclose(pc @ residual, 0.0, atol=1e-8)


from puremacro.hfi.surprises import aggregate_to_period


def test_aggregate_to_period_monthly():
    """Sum announcements within each month."""
    surprises = np.array([0.10, -0.05, 0.20, 0.03])
    dates = pd.to_datetime(["2020-01-15", "2020-01-29", "2020-02-12", "2020-03-08"])
    out = aggregate_to_period(surprises, dates, freq="M")
    assert out.loc["2020-01"] == pytest.approx(0.05)
    assert out.loc["2020-02"] == pytest.approx(0.20)
    assert out.loc["2020-03"] == pytest.approx(0.03)


def test_aggregate_to_period_quarterly():
    surprises = np.array([1.0, 2.0, 3.0])
    dates = pd.to_datetime(["2020-01-15", "2020-02-12", "2020-04-08"])
    out = aggregate_to_period(surprises, dates, freq="Q")
    assert out.loc["2020Q1"] == pytest.approx(3.0)
    assert out.loc["2020Q2"] == pytest.approx(3.0)


def test_aggregate_to_period_fills_missing_with_zero():
    """Periods with no announcement should appear with value 0, not be dropped."""
    surprises = np.array([1.0, 2.0])
    dates = pd.to_datetime(["2020-01-15", "2020-04-08"])
    out = aggregate_to_period(surprises, dates, freq="M")
    # Feb and Mar 2020 should be present and zero
    assert "2020-02" in out.index.astype(str).tolist() or out.loc["2020-02"] == 0.0
    assert out.loc["2020-02"] == pytest.approx(0.0)
    assert out.loc["2020-03"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Day count and end-of-month contract, against the contract's own payoff
# ---------------------------------------------------------------------------

def _contract_rates(day, days, r_old, r_new):
    """Average daily funds rate of the announcement month and of the next one.

    The target changes on ``day`` and the funds rate follows from the next day
    (Kuttner 2001; Gurkaynak, Sack and Swanson 2005, eq. B.1). Fed funds futures
    settle on the average over all calendar days of the month.
    """
    month = np.where(np.arange(1, days + 1) <= day, r_old, r_new)
    return month.mean(), r_new


@pytest.mark.parametrize("days", [28, 30, 31])
def test_gk2015_surprise_inverts_the_futures_payoff(days):
    """Markets expected no change and the target moved by 25 bp on each day."""
    day = np.arange(1, days - 6)                      # at least 7 days left
    post = np.array([_contract_rates(d, days, 1.0, 1.25)[0] for d in day])
    s = gk2015_surprise(np.ones(len(day)), post, days - day, days)
    np.testing.assert_allclose(s, 0.25, atol=1e-13)


def test_gk2015_surprise_uses_the_next_month_contract_late_in_the_month(recwarn):
    days = 31
    day = np.arange(1, days + 1)
    rates = np.array([_contract_rates(d, days, 1.0, 1.25) for d in day])
    # Half a basis point of pricing noise in the current-month contract (GSS, fn. 3).
    noisy = rates[:, 0] + 0.005
    s = gk2015_surprise(np.ones(days), noisy, days - day, days,
                        next_month_pre=np.ones(days), next_month_post=rates[:, 1])
    late = days - day < 7
    assert late.sum() == 7                            # the 25th to the 31st
    np.testing.assert_allclose(s[late], 0.25, atol=1e-15)
    np.testing.assert_allclose(s[~late], 0.25 + 0.005 * days / (days - day[~late]), atol=1e-13)
    as_prices = gk2015_surprise(99 * np.ones(days), 100 - noisy, days - day, days, quote="price",
                                next_month_pre=99 * np.ones(days), next_month_post=100 - rates[:, 1])
    np.testing.assert_allclose(as_prices, s, atol=1e-12)
    assert len(recwarn) == 0


def test_gk2015_surprise_warns_about_late_announcements_without_the_next_contract():
    with pytest.warns(UserWarning, match=r"1 announcement\(s\).*reaches 30"):
        s = gk2015_surprise([5.0, 5.0], [5.01, 5.01], [15, 1], 30)
    np.testing.assert_allclose(s, [0.02, 0.30])       # applied as written
    with pytest.raises(ValueError, match="next_month_pre"):
        gk2015_surprise([5.0], [5.01], [0], 30)
    with pytest.raises(ValueError, match="or neither"):
        gk2015_surprise([5.0], [5.01], [3], 30, next_month_pre=[5.0])


# ---------------------------------------------------------------------------
# Missing surprises
# ---------------------------------------------------------------------------

def test_aggregate_missing_surprise_is_not_zero():
    dates = pd.to_datetime(["2020-01-29", "2020-03-03", "2020-03-15", "2020-05-20"])
    surprises = np.array([0.10, np.nan, -0.05, 0.02])
    with pytest.warns(UserWarning, match="2020-03-03"):
        total = aggregate_to_period(surprises, dates)
    np.testing.assert_array_equal(total, [0.10, 0.0, np.nan, 0.0, 0.02])
    with pytest.warns(UserWarning, match="missing"):
        spread = aggregate_to_period(surprises, dates, method="gk2015")
    # A surprise on day k of D is split (D - k + 1)/D and (k - 1)/D, so a missing
    # one in March leaves March and April unknown and the other periods as they were.
    expected = [0.10 * 3 / 31, 0.10 * 28 / 31, np.nan, np.nan, 0.02 * 12 / 31, 0.02 * 19 / 31]
    np.testing.assert_allclose(spread, expected, atol=1e-15)
    # A missing surprise on the first day of a month does not reach the next one.
    with pytest.warns(UserWarning):
        first_day = aggregate_to_period([np.nan], pd.to_datetime(["2020-03-01"]), method="gk2015")
    np.testing.assert_array_equal(first_day, [np.nan, 0.0])


def test_aggregate_without_the_missing_announcement_counts_it_as_none(recwarn):
    dates = pd.to_datetime(["2020-01-29", "2020-03-03"])
    s = pd.Series([0.10, np.nan], index=dates).dropna()
    out = aggregate_to_period(s.to_numpy(), s.index)
    assert list(out) == [0.10]
    assert len(recwarn) == 0
    with pytest.raises(ValueError, match="missing values"):
        aggregate_to_period([0.1], [pd.NaT])
