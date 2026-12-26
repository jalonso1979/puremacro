"""Observed SCF balance rankings with no generated household inputs."""

from importlib.resources import files

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from puremacro.models import household_liquidity as hl
from puremacro.models import observed_consumption as oc

MEASURES = ("checking", "deposits", "deposits_cd")


def test_common_selection_and_counts():
    original = oc.scf_profile()
    narrow = hl.liquidity_profile(measure="checking")
    waves = narrow.groupby(level="year").first()
    assert waves.retained.tolist() == [2012, 1946, 2870, 2964, 3161, 2898, 2097]
    assert waves.retained.sum() == 17948
    assert waves.households.sum() == 38053
    assert waves.checking_sample.sum() == 21516
    assert (narrow.checking_sample == original.retained).all()
    assert (narrow.retained_weight < original.retained_weight).all()
    assert narrow.retained_weight.between(.45, .53).all()
    assert len(narrow) == 35
    receipt = narrow.attrs["sources"]
    for wave in receipt["waves"]:
        row = waves.loc[wave["year"]]
        assert row.retained == wave["stages"][-1]["retained"]
        assert row.retained_weight == pytest.approx(wave["stages"][-1]["retained_weight"])
        assert row.checking_sample - sum(s["excluded"] for s in wave["stages"]) == row.retained


@pytest.mark.parametrize("measure", MEASURES)
def test_shares_and_recovered_totals(measure):
    frame = hl.liquidity_profile(measure=measure)
    assert frame.attrs["measure"] == measure
    assert_allclose(frame.mass, .2)
    assert_allclose(frame.groupby(level="year").sum()[["food_share", "balance_share"]], 1.)
    for key in ("food", "balance"):
        levels = frame["mean_" + key] * frame.mass
        assert_allclose(levels / levels.groupby(level="year").transform("sum"), frame[key + "_share"])
    assert frame.groupby(level="year").mean_balance.diff().dropna().ge(0).all()
    narrow = hl.liquidity_profile(measure="checking")
    for key in ("households", "retained", "retained_weight", "checking_sample"):
        pd.testing.assert_series_equal(frame[key], narrow[key])
    assert_allclose(frame.mean_food.groupby(level="year").mean(),
                    narrow.mean_food.groupby(level="year").mean(), rtol=1e-10)


def test_broader_balances_and_reranking():
    a, b, c = [hl.liquidity_profile(measure=m) for m in MEASURES]
    for x, y in [(a, b), (b, c)]:
        assert (x.zero_balance_share >= y.zero_balance_share).all()
        assert (x.mean_balance <= y.mean_balance + 1e-8).all()
    y = np.int64(2022)
    panels = [hl.liquidity_profile(y, measure=m) for m in MEASURES]
    assert_allclose([p.food_share.loc[5] for p in panels],
                    [.256732935309, .24767351525, .240769598931])
    assert_allclose([p.balance_share.loc[5] for p in panels],
                    [.854220829592, .846281009443, .853631883585])
    assert_allclose(hl.liquidity_overlap(measure="checking"), 1.)
    bounds = hl.liquidity_overlap(y)
    assert_allclose(bounds.loc[5], .674318788071)
    assert_allclose(bounds.loc[4], [.399965852508, .401587595353])
    assert_allclose(hl.liquidity_overlap(y, measure="deposits_cd").loc[5], .65724960628)
    all_bounds = hl.liquidity_overlap()
    assert (all_bounds.overlap_lower <= all_bounds.overlap_upper).all()
    assert all_bounds.overlap_lower.between(0, 1).all()
    assert all_bounds.overlap_upper.between(0, 1).all()


@pytest.mark.parametrize("api", [hl.liquidity_profile, hl.liquidity_overlap])
def test_invalid_filters(api):
    for year in [2021, 2022., True, "2022", 2001]:
        with pytest.raises(ValueError, match="survey year"):
            api(year)
    for measure in ["liquid_wealth", "all", None, ["checking"]]:
        with pytest.raises(ValueError, match="measure"):
            api(measure=measure)


@pytest.mark.parametrize("changed", ["liquidity.csv", "scf_sources.json"])
def test_integrity_of_tabulation_and_base_screen(tmp_path, monkeypatch, changed):
    observed = files("puremacro.models").joinpath("_observed")
    folder = tmp_path / "_observed"
    folder.mkdir()
    for name in ["liquidity.csv", "liquidity_sources.json", "scf_sources.json"]:
        (folder / name).write_bytes(observed.joinpath(name).read_bytes())
    with (folder / changed).open("ab") as f:
        f.write(b"\n")
    for mod in (hl, oc):
        monkeypatch.setattr(mod, "files", lambda _: tmp_path)
    with pytest.raises(ValueError, match="checksum|receipt"):
        hl.liquidity_profile()
