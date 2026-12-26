"""Audit the observed PWT and SCF aggregates. No constructed family records."""

from importlib import import_module
from importlib.resources import files
import json

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from puremacro.models.wealth_targets import wealth_targets


def test_pwt_output_side_capital_ratio_and_factor_shares():
    t = wealth_targets()
    assert isinstance(t, pd.Series)
    assert t.attrs["year"] == 2022 and t.attrs["country"] == "USA"
    pwt = t.attrs["sources"]["pwt"]
    assert pwt["doi"] == "10.34894/FABVLR"
    assert "Output-side" in pwt["labels"]["cgdpo"]
    assert all("current PPPs" in pwt["labels"][k] for k in ("cn", "cgdpo"))
    assert t.capital_output == pytest.approx(79490376 / 24274456)
    assert t.attrs["alpha"] == pytest.approx(1 - 0.5761831402778625)
    assert t.attrs["delta"] == pytest.approx(0.04700671136379242)
    assert t.attrs["sensitivity"]["cn/cgdpe"] == pytest.approx(79490376 / 24981534)
    assert t.attrs["sensitivity"]["rnna/rgdpna"] == pytest.approx(79490152 / 24276130)


def test_scf_net_worth_by_family_including_negative_balances():
    t = wealth_targets()
    scf = t.attrs["sources"]["scf"]
    assert scf["families"] == 4595
    assert scf["records"] == 22975
    assert scf["implicates"] == 5 and scf["replicates"] == 999
    assert scf["archives"]["summary"]["sha256"].startswith("474753142e74a474")
    assert scf["archives"]["replicates"]["sha256"].startswith("0135b0bcc2858bd3")
    assert list(t.index) == ["capital_output", "wealth_gini", "top10_share",
                             "top1_share", "bottom50_share", "nonpositive_share"]
    # Independently recomputed via pairwise absolute differences and exact
    # weighted mass overlap below the 0.90, 0.99 and 0.50 population cutoffs.
    assert_allclose(t.iloc[1:], [0.829783026300104, 0.733544702313041, 0.350992211018392,
                                 0.021999734096103, 0.078750730745332], rtol=0, atol=1e-13)
    assert_allclose(list(t.attrs["standard_errors"].values()),
                    [0.003926479599298, 0.009020153481626, 0.010085962739855,
                     0.000927451725928, 0.003545777401193], rtol=0, atol=1e-13)


@pytest.mark.parametrize("floor", [False, True])
def test_five_implicate_estimates_and_combined_covariance(floor):
    t = wealth_targets(floor_negative=floor)
    path = files("puremacro.models").joinpath("_observed").joinpath("wealth_targets.json")
    summary = json.loads(path.read_bytes())["floor_negative" if floor else "networth"]
    points = np.asarray(summary["implicates"])
    assert points.shape == (5, 5)
    assert_allclose(t.iloc[1:], points.mean(axis=0))
    assert not np.isclose(t.wealth_gini, points[0, 0])
    covariance = pd.DataFrame(t.attrs["covariance"])
    assert list(covariance.index) == list(covariance.columns) == list(t.index[1:])
    expected = summary["sampling_covariance"] + 1.2 * np.cov(points.T)
    assert_allclose(covariance, expected)
    assert np.linalg.eigvalsh(covariance).min() > 0
    se = t.attrs["standard_errors"]
    assert list(se) == list(t.index[1:])
    assert_allclose(list(se.values()), np.sqrt(np.diag(covariance)))


def test_zero_floor_keeps_families_and_recomputes_shares_and_uncertainty():
    raw = wealth_targets()
    floor = wealth_targets(floor_negative=True)
    assert raw.attrs["floor_negative"] is False
    assert floor.attrs["floor_negative"] is True
    assert raw.nonpositive_share == floor.nonpositive_share
    assert raw.capital_output == floor.capital_output
    assert floor.wealth_gini == pytest.approx(0.824611044349435)
    assert floor.bottom50_share == pytest.approx(0.024805409010808)
    assert floor.attrs["standard_errors"]["wealth_gini"] == pytest.approx(0.0038798545086)
    assert floor.iloc[1:].to_dict() == raw.attrs["sensitivity"]["floor_negative"]
    assert raw.iloc[1:].to_dict() == floor.attrs["sensitivity"]["networth"]
    with pytest.raises(TypeError, match="bool"):
        wealth_targets(floor_negative="false")


def test_independent_loads_and_corrupt_aggregate_rejection(tmp_path, monkeypatch):
    t = wealth_targets()
    t.attrs["sources"]["pwt"].clear()
    assert "values" in wealth_targets().attrs["sources"]["pwt"]
    module = import_module("puremacro.models.wealth_targets")
    root = tmp_path / "_observed"
    root.mkdir()
    (root / "wealth_targets.json").write_bytes(b"{}")
    monkeypatch.setattr(module, "files", lambda package: tmp_path)
    with pytest.raises(ValueError, match="checksum"):
        wealth_targets()
