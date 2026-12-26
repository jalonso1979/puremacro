"""Paired SCF summaries. No generated family records."""

from importlib.resources import files

import numpy as np
import pytest
from numpy.testing import assert_allclose

from puremacro.models import household_panel as hp


def test_retained_families_not_implicates():
    p = hp.card_panel()
    meta = p.attrs["sources"]
    assert meta["records"] == 5 * meta["public_families"] == 19285
    last = meta["public_families"]
    for stage in meta["stages"]:
        last -= stage["invalid_or_flagged"] + stage["inconsistent"]
        assert last == stage["retained"]
    assert last == 1895
    assert p.families.tolist() == [644, 1251, 1895]
    assert meta["stages"][-1]["weight_share"] == pytest.approx(0.545508002828)
    assert_allclose(p.weight_share.iloc[:2].sum(), 1)
    assert_allclose(p[["smaller", "unchanged", "larger"]].sum(axis=1), 1)


def test_paired_change_and_replicate_contrast():
    p = hp.card_panel()
    assert_allclose(p.change, [34.0176872404, -107.4654179114, -48.1273249508])
    assert_allclose(p.change_se, [19.4411637134, 45.0253021626, 28.500114537])
    assert_allclose(p.charges_2009 - p.charges_2007, p.change, atol=1e-9)
    gap = p.attrs["contrast"]
    assert gap["change"] == pytest.approx(p.change.iloc[0]-p.change.iloc[1])
    assert gap["se"] == pytest.approx(47.2455597765)
    assert not np.isclose(gap["se"], np.hypot(*p.change_se.iloc[:2]))


@pytest.mark.parametrize("group", ["below_1000", "at_least_1000", "all"])
def test_card_status_and_dollar_decomposition(group):
    row = hp.card_panel().loc[group]
    f = hp.card_transitions().loc[group]
    assert f.families.sum() == row.families
    assert f.share.sum() == pytest.approx(1)
    assert f.contribution.sum() == pytest.approx(row.change)
    assert (f.contribution.unstack().drop("positive").drop(columns="positive") == 0).all().all()
    for axis, year in (("from_state", 2007), ("to_state", 2009)):
        m = f.share.groupby(level=axis).sum()
        assert m.no_card == pytest.approx(1-row[f"card_{year}"])
        assert m.zero_charges == pytest.approx(row[f"card_{year}"]-row[f"positive_{year}"])
        assert m.positive == pytest.approx(row[f"positive_{year}"])


def test_joint_probabilities_need_row_denominators():
    p = hp.card_transitions().loc["at_least_1000"].share.unstack()
    given = p.div(p.sum(axis=1), axis=0)
    assert_allclose(given.sum(axis=1), 1)
    assert p.loc["positive", "positive"] == pytest.approx(.5283124877)
    assert .79 < given.loc["positive", "positive"] < .80
    assert given.loc["positive", "no_card"] < given.loc["positive", "zero_charges"]


def test_independent_returns_do_not_leak_mutations():
    p = hp.card_panel()
    p.pop("change")
    p.attrs["sources"].clear()
    assert hp.card_panel().attrs["sources"]["public_families"] == 3857
    assert "change" in hp.card_panel()


@pytest.mark.parametrize("bad", ["card_panel.csv", "card_transitions.csv"])
def test_require_both_authentic_tables(monkeypatch, tmp_path, bad):
    root = files("puremacro.models").joinpath("_observed")
    out = tmp_path / "_observed"
    out.mkdir()
    for name in ("card_panel.csv", "card_transitions.csv", "card_panel_sources.json"):
        raw = root.joinpath(name).read_bytes()
        (out/name).write_bytes(raw[:-1] if name == bad else raw)
    monkeypatch.setattr(hp, "files", lambda _: tmp_path)
    for fn in (hp.card_panel, hp.card_transitions):
        with pytest.raises(ValueError, match="checksum mismatch"):
            fn()
