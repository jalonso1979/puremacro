"""Tests for puremacro.climate.monthly_dl."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def _synthetic_single_region(
    T: int = 600, cdd_true: float = 0.05, hdd_true: float = -0.03, seed: int = 0,
) -> pd.DataFrame:
    """Monthly DGP with known shock betas + month and year FE noise."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("1970-01-01")
    dates = pd.date_range(start, periods=T, freq="MS")
    cdd = abs(rng.normal(loc=80, scale=15, size=T))
    hdd = abs(rng.normal(loc=140, scale=20, size=T))
    month_fe = np.tile(rng.normal(scale=0.1, size=12), T // 12 + 1)[:T]
    year_fe = np.repeat(rng.normal(scale=0.05, size=T // 12 + 1), 12)[:T]
    eps = rng.normal(scale=0.01, size=T)
    log_births = cdd_true * cdd + hdd_true * hdd + month_fe + year_fe + eps
    return pd.DataFrame({
        "date": dates,
        "calendar_month": dates.month,
        "year": dates.year,
        "cdd": cdd,
        "hdd": hdd,
        "log_births": log_births,
    })


def test_make_dl_lags_creates_correct_columns():
    from puremacro.climate.monthly_dl import make_dl_lags
    df = _synthetic_single_region(T=50)
    out = make_dl_lags(df, cols=["cdd", "hdd"], n_lags=3, sort_by=["date"])
    for col in ["cdd_lag1", "cdd_lag2", "cdd_lag3", "hdd_lag1", "hdd_lag2", "hdd_lag3"]:
        assert col in out.columns, f"missing {col}"
    # First n_lags rows should have NaN in the lag columns.
    assert out["cdd_lag1"].isna().sum() == 1
    assert out["cdd_lag3"].isna().sum() == 3


def test_recovers_known_betas_on_synthetic_data():
    from puremacro.climate.monthly_dl import monthly_dl
    df = _synthetic_single_region(cdd_true=0.05, hdd_true=-0.03)
    out = monthly_dl(
        df, shock_cols=("cdd", "hdd"), response_col="log_births",
        n_lags=0,
    )
    assert abs(out["cdd_betas"][0] - 0.05) < 0.01, f"cdd β recovered: {out['cdd_betas'][0]}"
    assert abs(out["hdd_betas"][0] - (-0.03)) < 0.01, f"hdd β recovered: {out['hdd_betas'][0]}"


def test_n_lags_zero_returns_contemporaneous_only():
    from puremacro.climate.monthly_dl import monthly_dl
    df = _synthetic_single_region(T=200)
    out = monthly_dl(
        df, shock_cols=("cdd", "hdd"), response_col="log_births", n_lags=0,
    )
    assert len(out["cdd_betas"]) == 1
    assert len(out["hdd_betas"]) == 1


def test_panel_mode_with_region_col():
    from puremacro.climate.monthly_dl import monthly_dl
    rng = np.random.default_rng(0)
    rows = []
    for r in range(4):
        for t, d in enumerate(pd.date_range("1970-01-01", periods=600, freq="MS")):
            cdd = abs(rng.normal(loc=80, scale=15))
            hdd = abs(rng.normal(loc=140, scale=20))
            response = 0.04 * cdd - 0.02 * hdd + rng.normal(scale=0.02)
            rows.append({
                "region": f"R{r}",
                "date": d,
                "calendar_month": d.month,
                "year": d.year,
                "cdd": cdd, "hdd": hdd,
                "log_births": response,
            })
    df = pd.DataFrame(rows)
    out = monthly_dl(
        df, shock_cols=("cdd", "hdd"), response_col="log_births",
        n_lags=0, region_col="region", panel_fe="region",
    )
    assert "cdd_betas" in out
    assert "hdd_betas" in out
    assert out["n_regions"] == 4
    # Recovery within reasonable tolerance on T=2400 observations.
    assert abs(out["cdd_betas"][0] - 0.04) < 0.01
    assert abs(out["hdd_betas"][0] - (-0.02)) < 0.01


def test_biological_benchmark_equals_first_shock_sum():
    from puremacro.climate.monthly_dl import monthly_dl
    df = _synthetic_single_region(T=200, seed=7)
    out = monthly_dl(
        df, shock_cols=("cdd", "hdd"), response_col="log_births", n_lags=3,
    )
    assert out["biological_benchmark"] == pytest.approx(sum(out["cdd_betas"]))


def _gappy_regional_panel(seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Response with known lag coefficients; 15% of the region-months are lost."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("1990-01-01", periods=120, freq="MS")
    true = np.array([1.0, 0.8, 0.6, 0.4])
    frames = []
    for r in range(5):
        x = rng.standard_normal(len(dates))
        resp = sum(b * np.concatenate([np.zeros(k), x[: len(x) - k]]) for k, b in enumerate(true))
        resp = resp + 0.1 * rng.standard_normal(len(dates))
        frames.append(pd.DataFrame({
            "region": f"R{r}", "calendar_month": dates.month, "year": dates.year,
            "cdd": x, "log_births": resp}))
    df = pd.concat(frames, ignore_index=True)
    lost = rng.random(len(df)) < 0.15
    nan_rows = df.copy()
    nan_rows.loc[lost, ["cdd", "log_births"]] = np.nan
    return df[~lost].copy(), nan_rows, true


@pytest.mark.parametrize("panel", [True, False])
def test_absent_months_are_not_skipped_by_the_lags(panel):
    """A lag is a calendar month whether the missing month has a NaN row or no row."""
    from puremacro.climate.monthly_dl import monthly_dl

    absent, nan_rows, true = _gappy_regional_panel()
    kw = dict(shock_cols=("cdd",), n_lags=3)
    if panel:
        kw.update(region_col="region", panel_fe="region")
    else:
        absent, nan_rows = (d[d["region"] == "R0"] for d in (absent, nan_rows))
    a, b = monthly_dl(absent, **kw), monthly_dl(nan_rows, **kw)
    np.testing.assert_allclose(a["cdd_betas"], true, atol=0.06)
    np.testing.assert_allclose(a["cdd_betas"], b["cdd_betas"], rtol=1e-8)
    np.testing.assert_allclose(a["cdd_ses"], b["cdd_ses"], rtol=1e-8)
    assert a["n_obs"] == b["n_obs"]


def test_month_missing_in_every_region_is_not_skipped():
    from puremacro.climate.monthly_dl import monthly_dl

    absent, _, true = _gappy_regional_panel(seed=1)
    gone = (absent["year"] == 1994) & absent["calendar_month"].between(3, 5)
    out = monthly_dl(absent[~gone], shock_cols=("cdd",), n_lags=3, region_col="region",
                     panel_fe="region")
    np.testing.assert_allclose(out["cdd_betas"], true, atol=0.06)


def test_make_dl_lags_keeps_the_rows_of_the_input():
    from puremacro.climate.monthly_dl import make_dl_lags

    absent, nan_rows, _ = _gappy_regional_panel(seed=2)
    out = make_dl_lags(absent, cols=["cdd"], n_lags=2,
                       sort_by=["region", "year", "calendar_month"])
    assert len(out) == len(absent)
    key = ["region", "year", "calendar_month"]
    full = nan_rows.sort_values(key).set_index(key)["cdd"]
    ref = full.groupby(level="region").shift(2).reindex(pd.MultiIndex.from_frame(out[key]))
    np.testing.assert_allclose(out["cdd_lag2"].to_numpy(), ref.to_numpy())
    with pytest.raises(ValueError, match="duplicated"):
        make_dl_lags(pd.concat([absent, absent.iloc[[3]]]), cols=["cdd"], n_lags=1, sort_by=key)


def test_single_region_uses_lags_from_the_previous_year():
    """January's lag is December's value, so the default 12 lags lose 12 months only."""
    from puremacro.climate.monthly_dl import monthly_dl

    df = _synthetic_single_region(T=240)
    out = monthly_dl(df)
    assert out["n_obs"] == 240 - 12
    lagged = df[["cdd", "hdd"]].copy()
    X = [np.ones(240)] + [lagged[c].shift(k) for c in ("cdd", "hdd") for k in range(13)]
    dummies = pd.get_dummies(df["calendar_month"], drop_first=True, dtype=float)
    years = pd.get_dummies(df["year"].where(df["year"] > df["year"].min()), dtype=float)
    X = np.column_stack([*X, dummies, years.iloc[:, 1:]])[12:]
    ref = np.linalg.lstsq(X, df["log_births"].to_numpy()[12:], rcond=None)[0]
    np.testing.assert_allclose(out["cdd_betas"], ref[1:14], atol=1e-8)
    np.testing.assert_allclose(out["hdd_betas"], ref[14:27], atol=1e-8)


@pytest.mark.parametrize("minor", [[3, 6, 9, 12], [1, 2, 3, 4]])
def test_quarterly_rows_have_quarterly_lags(minor):
    """Month numbers 3, 6, 9, 12 or quarter numbers 1-4: one lag is one quarter."""
    from puremacro.climate.monthly_dl import make_dl_lags

    df = pd.DataFrame({"g": "a", "year": np.repeat(np.arange(2000, 2010), 4),
                       "m": np.tile(minor, 10), "v": np.arange(40.0)})
    out = make_dl_lags(df, cols=["v"], n_lags=1, sort_by=["g", "year", "m"])
    np.testing.assert_allclose(out["v_lag1"].to_numpy()[1:], np.arange(39.0))
    out = make_dl_lags(df.drop(index=17), cols=["v"], n_lags=1, sort_by=["g", "year", "m"])
    assert out["v_lag1"].isna().sum() == 2 and np.isnan(out.loc[18, "v_lag1"])
