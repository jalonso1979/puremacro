"""Joint design uncertainty in repeated cross-sections."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from puremacro.fetch.micro import (
    MicroFrame, SurveyDesign, SurveyTimeSeriesPanel, repeated_cross_section_panel,
)

LABELS = ("low", "middle", "high")


def _wave(method="bootstrap", *, vintage="Q1"):
    df = pd.DataFrame({
        "bin": ["low", "low", "high", "middle", "middle", None],
        "w": [2, 1, 1, 2, 4, 1], "r1": [1, 2, 3, 1, 0, 5],
        "r2": [2, 2, 1, 1, 2, 0], "r3": [1, 1, 1, 1, 1, 0],
        "s": [1, 1, 1, 2, 2, 1], "id": [1, 1, 2, 1, 1, 3],
    }, index=[1, 1, 2, 2, 3, 3])
    if method == "taylor":
        design = SurveyDesign("w", method="taylor", strata="s", psu="id")
    elif method == "none":
        design = SurveyDesign.weights_only("w")
    else:
        design = SurveyDesign("w", ("r1", "r2", "r3"), method, 0.5, mse=method == "sdr")
    return MicroFrame(df, design, "household", "fixture", vintage)


def _panel(frame):
    return repeated_cross_section_panel({1: frame}, "bin", categories=LABELS)


@pytest.mark.parametrize("method", ["bootstrap", "sdr", "taylor"])
def test_joint_design_agrees_with_scalar_estimators_and_signed_contrast(method):
    frame = _wave(method)
    panel = _panel(frame)
    assert isinstance(panel, SurveyTimeSeriesPanel)
    scalar = frame.share("bin").set_index("bin").loc[list(LABELS)]
    np.testing.assert_allclose(panel.shares.loc[1], scalar.estimate)
    np.testing.assert_allclose(panel.standard_errors.loc[1], scalar.se)
    cov = panel.covariance[0]
    np.testing.assert_allclose(cov, cov.T, atol=1e-16)
    np.testing.assert_allclose(cov.sum(axis=0), 0, atol=1e-15)
    assert np.linalg.eigvalsh(cov).min() >= -1e-15
    frame.data["signed"] = frame.data.bin.map(dict(low=1, middle=0, high=-1))
    expected = frame.mean("signed")
    gap = panel.contrast({"low": 1, "high": -1})
    np.testing.assert_allclose(gap.loc[1], expected.loc[0, ["estimate", "se"]])
    assert gap.se.iloc[0] ** 2 != pytest.approx(cov[0, 0] + cov[2, 2])


def test_taylor_domain_keeps_empty_psu_and_singleton_stratum():
    # PSU totals of the weighted, centred indicators / 10. The nonresponding
    # third PSU in stratum 1 has zero influence but affects the correction.
    point = np.array([.3, .6, .1])
    t = (np.array([[3, 0, 0], [0, 0, 1], [0, 0, 0], [0, 6, 0]])
         - np.array([3, 1, 0, 6])[:, None] * point) / 10
    dev = t[:3] - t[:3].mean(axis=0)
    expected = 1.5 * dev.T @ dev + np.outer(t[3], t[3])
    np.testing.assert_allclose(_panel(_wave("taylor")).covariance[0], expected)


@pytest.mark.parametrize("only", [1, None])
def test_rubin_matrix_uses_declared_variance_implicate(only):
    f = _wave()
    g = f.data.copy()
    g["bin"] = ["middle", "middle", "low", "high", "high", None]
    q1, q2 = _panel(f), _panel(replace(f, data=g))
    if only:
        g[["r1", "r2", "r3"]] = np.nan  # unused by this design
    merged = pd.concat([f.data.assign(m=1), g.assign(m=2)])
    design = replace(f.design, implicate="m", variance_implicate=only)
    result = _panel(replace(f, design=design, data=merged))
    within = q1.covariance if only else (q1.covariance + q2.covariance) / 2
    diff = (q1.shares - q2.shares).to_numpy()[0]
    np.testing.assert_allclose(result.shares, (q1.shares + q2.shares) / 2)
    np.testing.assert_allclose(result.covariance[0], within[0] + .75 * np.outer(diff, diff))
    assert result.summary_frame()["implicates"].tolist() == [2] * 3


def test_order_absent_groups_provenance_and_no_design():
    first, second = _wave(), _wave("none", vintage="Q2")
    first.data["bin"] = first.data.bin.replace("middle", "high")
    result = repeated_cross_section_panel(
        iter([(2025, first), (2022, second)]), "bin", categories=LABELS)
    assert list(result.shares.index) == [2025, 2022]
    assert list(result.shares.columns) == list(LABELS)
    assert result.shares.loc[2025, "middle"] == 0
    assert (result.covariance[0, 1] == 0).all()
    assert np.isnan(result.covariance[1]).all()
    assert result.contrast({"high": 1}).loc[2022, "estimate"] == pytest.approx(.1)
    assert np.isnan(result.contrast({"high": 1}).loc[2022, "se"])
    summary = result.summary_frame()
    assert summary.vintage.tolist() == ["Q1"] * 3 + ["Q2"] * 3
    assert summary.n.tolist() == [5] * 6
    first.data["w"] = 0
    exported = result.shares
    exported.iloc[0, 0] = -999
    assert result.shares.iloc[0, 0] == pytest.approx(.3)
    with pytest.raises(ValueError):
        result.covariance.setflags(write=True)


@pytest.mark.parametrize("categories", [(), "low", ("low", "low"), ("low", "high"), ("low", None)])
def test_cannot_silently_lose_categories(categories):
    with pytest.raises(ValueError, match="categor"):
        repeated_cross_section_panel({1: _wave()}, "bin", categories=categories)


@pytest.mark.parametrize("col,bad", [("w", -1), ("w", np.inf), ("r1", None), ("r2", -1)])
def test_bad_weights_fail_with_wave(col, bad):
    wave = _wave()
    wave.data[col] = wave.data[col].astype(float)
    wave.data.iloc[0, wave.data.columns.get_loc(col)] = bad
    with pytest.raises(ValueError, match="wave 1"):
        _panel(wave)


def test_reject_incomplete_design_and_invalid_contrasts():
    f = _wave()
    f.data["r1"] = 0
    with pytest.raises(ValueError, match="replicate"):
        _panel(f)
    f = _wave("taylor")
    f.data["id"] = np.nan
    with pytest.raises(ValueError, match="id"):
        _panel(f)
    f = _wave()
    f.data["m"] = 2
    f.design = replace(f.design, implicate="m", variance_implicate=1)
    with pytest.raises(ValueError, match="implicate"):
        _panel(f)
    panel = _panel(_wave())
    for invalid in ({"unseen": 1}, {"low": np.nan}, {}):
        with pytest.raises(ValueError):
            panel.contrast(invalid)


def test_wave_labels_and_units():
    f = _wave()
    for bad in ([], [(1, f), (1, f)], {1: f, 2: replace(f, unit="person")}):
        with pytest.raises(ValueError):
            repeated_cross_section_panel(bad, "bin", categories=LABELS)


def test_share_targets_preserve_all_estimable_directions_and_fit():
    from puremacro.structural import fit_structural

    result = _panel(_wave())
    targets = result.moment_targets(1)
    proj = targets.metadata["projection_matrix"]
    np.testing.assert_allclose(proj @ np.ones(3), 0, atol=1e-15)
    np.testing.assert_allclose(proj.T @ targets.values + 1/3, result.shares.iloc[0])
    np.testing.assert_allclose(proj.T @ targets.covariance @ proj, result.covariance[0])
    assert targets.metadata["categories"] == LABELS
    assert targets.metadata["source"] == "fixture"
    fit = fit_structural(lambda p: proj @ np.array([p[0], p[1], 1 - p.sum()]),
                         targets, [.2, .5], moment_labels=targets.labels)
    np.testing.assert_allclose(fit.theta, result.shares.iloc[0, :2], atol=1e-10)
    np.testing.assert_allclose(fit.covariance, result.covariance[0, :2, :2], atol=1e-9)


def test_missing_or_unidentified_design_produces_no_fit_targets():
    with pytest.raises(ValueError, match="variance"):
        _panel(_wave("none")).moment_targets(1)
    f = _wave()
    f.data["bin"] = "low"
    with pytest.raises(ValueError, match="rank"):
        _panel(f).moment_targets(1)
    f = _wave("taylor")
    f.data["id"] = f.data["s"] = 1
    with pytest.raises(ValueError, match="PSU"):
        _panel(f)
    f = _wave()
    f.design = replace(f.design, replicate_weights=("r1",))
    with pytest.raises(ValueError, match="replicates"):
        _panel(f)


@pytest.mark.parametrize("bad", [True, 2+3j, pd.Timestamp("2020-01-01")])
def test_nonnumeric_weights_are_not_cast_to_float(bad):
    f = _wave()
    f.data["w"] = bad
    with pytest.raises(ValueError, match="weights"):
        _panel(f)


def test_absent_first_group_contrast_is_exactly_constant():
    f = _wave("sdr")
    f.data["bin"] = ["b", "b", "c", "c", "d", "d"]
    panel = repeated_cross_section_panel({1: f}, "bin", categories=tuple("abcd"))
    assert panel.contrast({"a": 1}).se.item() == 0
    assert panel.contrast({"b": 1, "c": 1, "d": 1}).se.item() == 0
