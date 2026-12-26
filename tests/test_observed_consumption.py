"""US historical observations, survey tabulations and deterministic equilibrium checks."""

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from puremacro.models import observed_consumption as oc


def test_full_quarters_and_vintages():
    data = oc.consumption_history()
    assert data.index.equals(pd.period_range("1988Q2", "2019Q4", freq="Q"))
    assert len(data.attrs["sources"]["sources"]) == 2
    assert_allclose(data.orthogonalized_pp.iloc[[0, -1]], [0.16192347057597412, 0.08127727886087777])
    assert_allclose(data.growth_2024Q1.sum(), 100 * np.log(14093.9 / 5992.1))
    assert not data.growth_2024Q1.equals(data.growth_2020Q1)


@pytest.mark.parametrize("stem", ["consumption", "scf"])
def test_integrity_checked_before_use(stem, tmp_path, monkeypatch):
    root = oc.files("puremacro.models").joinpath("_observed")
    folder = tmp_path / "_observed"
    folder.mkdir()
    for suffix in (".csv", "_sources.json"):
        name = stem + suffix
        (folder / name).write_bytes(root.joinpath(name).read_bytes())
    with (folder / (stem + ".csv")).open("ab") as f:
        f.write(b"\n")
    monkeypatch.setattr(oc, "files", lambda _: tmp_path)
    with pytest.raises(ValueError, match="checksum"):
        oc._read(stem)


def test_estimates_against_independent_workbook_regressions():
    # Separate least squares and statsmodels Bartlett HAC, no df adjustment.
    result = oc.consumption_projection(horizons=[0, 1, 4, 8])
    est = result.estimates
    assert est.n.tolist() == [123, 122, 119, 115]
    assert est["first"].eq("1989Q2").all()
    assert est["last"].tolist() == ["2019Q4", "2019Q3", "2018Q4", "2017Q4"]
    assert_allclose(est.response, [-.007831233225803, -.09280084937958,
                                   -.45976368090601, -.74888092319612], atol=1e-10)
    assert_allclose(est.se, [.05714806993044, .08293747308327, .16552808590603,
                             .21545510949207], atol=1e-10)
    assert_allclose(est.loc[4, ["lower", "upper"]].astype(float),
                    [-.78419276771168, -.13533459410034], atol=1e-10)
    assert "2024Q1" in result.summary()
    assert np.isnan(result.omit_year.loc[4, 2019])
    assert_allclose(result.omit_year.min(axis=1), est.omit_min)
    assert_allclose(result.omit_year.max(axis=1), est.omit_max)


def test_omissions_preserve_calendar_time():
    # Omit 2008 origins without joining 2007 growth directly to 2009.
    data = oc.consumption_history()
    t = np.arange(4, len(data) - 4)
    t = t[data.index[t].year != 2008]
    s, g = data.orthogonalized_pp.to_numpy(), data.growth_2024Q1.to_numpy()
    design = np.column_stack([np.ones(len(t)), s[t]] +
                             [v[t-k] for v in (s, g) for k in range(1, 5)])
    lhs = sum(g[t+k] for k in range(5))
    effect = np.linalg.lstsq(design, lhs, rcond=None)[0][1] / 10
    assert_allclose(oc.consumption_projection(horizons=[4]).omit_year.loc[4, 2008], effect)


def test_measure_sample_and_scale():
    def row(**kw):
        return oc.consumption_projection(horizons=[4], **kw).estimates.loc[4]

    raw = row(measure="raw")
    assert raw.lower < 0 < raw.upper
    assert raw.response == pytest.approx(-.041693, abs=.000001)
    assert row(vintage="2020Q1").response == pytest.approx(-.41277, abs=.00002)
    assert row(start="1994Q1").response == pytest.approx(-.36228, abs=.00002)
    positive, negative = row(), row(scale_bp=-5)
    assert_allclose([negative.response, negative.lower, negative.upper],
                    -.5 * np.array([positive.response, positive.upper, positive.lower]))


@pytest.mark.parametrize("kwargs", [
    dict(start="1988Q1"), dict(end="2020Q1"), dict(start="2019Q1"), dict(ci=1),
    dict(scale_bp=0), dict(scale_bp=np.inf), dict(lags=-1), dict(lags=True),
    dict(horizons=[1, 1]), dict(horizons=[]), dict(horizons=[-1]), dict(horizons=[True]),
    dict(measure="target"), dict(vintage="latest"), dict(start="2016Q1", end="2014Q4"),
])
def test_reject_unavailable_or_invalid_specifications(kwargs):
    with pytest.raises(ValueError):
        oc.consumption_projection(**kwargs)


def test_reported_family_shares_and_retention():
    profile = oc.scf_profile()
    assert profile.shape[0] == 35
    grouped = profile.groupby(level="year")
    waves = grouped.first()
    assert waves.households.sum() == 38053
    assert waves.retained.sum() == 21516
    assert waves.retained_weight.between(.544, .621).all()
    assert_allclose(grouped.sum()[["mass", "food_share", "checking_share"]], 1)
    for item in ("checking", "food"):
        means = profile["mean_" + item]
        assert_allclose(means / means.groupby(level="year").transform("sum"), profile[item + "_share"])
    last = oc.scf_profile(2022)
    assert last.retained.iloc[0] == 2518
    assert_allclose(last.food_share.iloc[[0, -1]], [.170228306231, .257582280529])
    assert_allclose(last.checking_share.iloc[[0, -1]], [.0011461246784, .850678583017])
    with pytest.raises(ValueError):
        oc.scf_profile(2021)


def test_hank_shares_from_invariant_distribution():
    model = oc.hank_profile(n_a=160)
    assert_allclose(model.mass, .2, atol=1e-10)
    assert_allclose(model.sum(), 1)
    assert_allclose(model.consumption_share.iloc[[0, -1]], [.120292, .285187], atol=1e-6)
    assert_allclose(model.asset_share.iloc[[0, -1]], [.000131, .673760], atol=1e-6)
    assert model.attrs["diagnostics"]["upper_grid_mass"] < 1e-6
