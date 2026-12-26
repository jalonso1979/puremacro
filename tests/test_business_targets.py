"""Audit observed group estimates and their SCF survey uncertainty."""
from importlib import import_module
from importlib.resources import files
import json

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from puremacro.models.business_targets import business_targets
from puremacro.models.wealth_targets import wealth_targets


def receipt():
    return json.loads(files("puremacro.models").joinpath("_observed", "business_targets.json").read_bytes())


def test_same_survey_vintage_and_families_as_aggregate_wealth():
    t = business_targets()
    assert isinstance(t, pd.Series)
    scf = t.attrs["sources"]["scf"]
    aggregate = wealth_targets().attrs["sources"]["scf"]
    for key in ("families", "records", "implicates", "replicates", "archives"):
        assert scf[key] == aggregate[key]
    assert t.attrs["year"] == 2022 and t.attrs["country"] == "USA"
    assert scf["families"] == 4595 and scf["replicates"] == 999
    assert t.attrs["definition"] == "positive"
    assert "BUS > 0" in scf["definitions"]["positive"]
    assert "X3103" in scf["definitions"]["hbus"]
    assert "ACTBUS > 0" in scf["definitions"]["active"]


def test_positive_equity_owner_population_and_wealth_are_distinct():
    # Independent weighted-rank Ginis, fractional cutoff ties and all 999
    # published replicate estimates computed directly from the source files.
    t = business_targets()
    assert list(t.index) == [
        "owner_share", "owner_wealth_share", "owner_gini", "nonowner_gini",
        "owner_fraction_top10", "owner_fraction_top1", "owner_wealth_share_top10",
        "owner_wealth_share_top1", "owner_nonbusiness_share", "business_to_wealth",
    ]
    assert_allclose(t, [
        .128061324645739, .511267935155442, .780939167782096, .779833346416999,
        .453531768193943, .751420111292117, .635461696978110, .817615997124700,
        .372439846795000, .221217022131537,
    ], rtol=0, atol=1e-13)
    assert_allclose(list(t.attrs["standard_errors"].values()), [
        .004379210821641, .014795769350540, .010578811707519, .005749262077978,
        .021188376290507, .043123765291576, .019048922016842, .028095539243225,
        .015033662947768, .011698791817946,
    ], rtol=0, atol=1e-13)


def test_different_classifications_and_removing_equity_at_fixed_membership():
    t = business_targets()
    active = business_targets(definition="active")
    reported = business_targets(definition="hbus")
    assert_allclose([active.owner_share, active.owner_wealth_share],
                    [.114100805953998, .426542639200551], rtol=0, atol=1e-13)
    assert_allclose([reported.owner_share, reported.owner_wealth_share],
                    [.145814512256662, .532561800311641], rtol=0, atol=1e-13)
    assert active.owner_share < t.owner_share < reported.owner_share
    assert active.business_to_wealth == reported.business_to_wealth == t.business_to_wealth
    # All private equity is held by HBUS families in the observed file.
    # Reconstruct their share before averaging the five nonlinear estimates.
    data = receipt()
    p = pd.DataFrame(data["hbus"]["implicates"], columns=data["moments"])
    assert_allclose(p.owner_wealth_share,
                    p.business_to_wealth + (1-p.business_to_wealth)*p.owner_nonbusiness_share,
                    rtol=0, atol=1e-13)
    assert t.owner_share < t.owner_nonbusiness_share < t.owner_wealth_share


@pytest.mark.parametrize("definition", ["positive", "active", "hbus"])
def test_implicate_average_and_design_uncertainty(definition):
    t = business_targets(definition=definition)
    assert t.attrs["definition"] == definition
    assert t.to_dict() == t.attrs["sensitivity"][definition]
    data = receipt()[definition]
    estimates = np.array(data["implicates"])
    assert estimates.shape == (5, len(t))
    assert_allclose(t, estimates.mean(axis=0))
    between = np.cov(estimates, rowvar=False)
    assert_allclose(data["between_covariance"], between)
    covariance = pd.DataFrame(t.attrs["covariance"])
    assert list(covariance.index) == list(covariance.columns) == list(t.index)
    assert_allclose(covariance, np.asarray(data["sampling_covariance"]) + (6/5)*between)
    assert np.linalg.eigvalsh(covariance).min() >= -1e-15
    assert_allclose(np.sqrt(np.diag(covariance)), pd.Series(t.attrs["standard_errors"]))


def test_invalid_definition_and_integrity(tmp_path, monkeypatch):
    with pytest.raises(TypeError, match="definition"):
        business_targets(definition=True)
    with pytest.raises(ValueError, match="definition"):
        business_targets(definition="self_employed")
    business_targets().attrs["sources"].clear()
    assert "scf" in business_targets().attrs["sources"]
    bad = tmp_path / "_observed"
    bad.mkdir()
    (bad / "business_targets.json").write_bytes(b"{}")
    module = import_module("puremacro.models.business_targets")
    monkeypatch.setattr(module, "files", lambda _: tmp_path)
    with pytest.raises(ValueError, match="checksum"):
        business_targets()
