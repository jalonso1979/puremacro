"""Finite structural hypotheses, exact labels and retained unresolved rows."""
import math

import numpy as np
import pandas as pd
import pytest

from puremacro.structural import MomentTargets, moment_restriction_test
from puremacro.structural.candidates import MomentCandidateResult, test_moment_candidates


TARGET = MomentTargets([1., -.5], [[4., 1.], [1., 2.]], ("assets", "mpc"))


def _panel():
    # The first Cholesky column has unit whitened norm. Distances put two
    # candidates on opposite sides of the cutoff before accounting for error.
    index = pd.MultiIndex.from_tuples(
        [(.98, .5), (.96, .3), (.97, .5), (.96, .5), (.97, .3), (.98, .3)],
        names=["beta", "alpha"],
    )
    distance = np.array([3., 2.5, 0., 1.5, np.nan, 2.05])
    values = TARGET.values + distance[:, None] * np.array([2., .5])
    frame = pd.DataFrame(values, index=index, columns=TARGET.labels)
    return frame, pd.Series([.2, .4, .1, 0., .5, .2], index=index)


def test_correlated_pointwise_inversion_and_error_balls():
    predictions, radius = _panel()
    out = test_moment_candidates(TARGET, predictions, radius=radius, source="tail", kind="bound",
                                 calibration="gaussian_known", alpha=.1)
    assert isinstance(out, MomentCandidateResult)
    assert not out.continuous_complete and out.targets is TARGET
    table = out.to_frame()
    pd.testing.assert_index_equal(table.index, predictions.index)
    pd.testing.assert_frame_equal(table, out.to_dataframe())
    assert table.calibration.eq("gaussian_known").all()
    assert table.df.eq(2).all() and table.alpha.eq(.1).all()
    assert table.kind.eq("bound").all() and table.source.eq("tail").all()
    assert table.accepted.dtype == table.point_accepted.dtype == pd.BooleanDtype()
    # Independent covariance solves and closed-form chi-square(2) survival.
    valid = predictions.dropna()
    e = TARGET.values - valid.to_numpy()
    s = np.sum(e * np.linalg.solve(TARGET.covariance, e.T).T, axis=1)
    r = radius.loc[valid.index].to_numpy()
    observed = table.loc[valid.index]
    np.testing.assert_allclose(observed.statistic, s)
    np.testing.assert_allclose(observed.pvalue, np.exp(-s / 2))
    np.testing.assert_allclose(observed.critical_value, -2 * math.log(.1))
    np.testing.assert_allclose(observed.statistic_lower, np.maximum(0., np.sqrt(s) - r)**2)
    np.testing.assert_allclose(observed.statistic_upper, (np.sqrt(s) + r)**2)
    assert observed.point_accepted.tolist() == [False, False, True, True, True]
    assert table.status.tolist() == ["valid", "unresolved_decision", "valid", "valid",
                                     "nonfinite_moments", "unresolved_decision"]
    assert table.valid.tolist() == [True, False, True, True, False, False]
    assert table.accepted.isna().tolist() == [False, True, False, False, True, True]
    pd.testing.assert_index_equal(out.inner, predictions.index[[2, 3]])
    pd.testing.assert_index_equal(out.outer, predictions.index[1:])
    pd.testing.assert_index_equal(out.unresolved, predictions.index[[1, 4, 5]])
    assert out.summary().iloc[0][["n_accepted", "n_rejected", "n_unresolved"]].tolist() == [2, 1, 3]
    oracle = pd.concat([t.to_frame() for t in out.tests], ignore_index=True)
    pd.testing.assert_frame_equal(table.reset_index(drop=True), oracle)
    for label, result in zip(predictions.index, out.tests):
        assert result.test.metadata["candidate"] == label
        np.testing.assert_array_equal(result.test.covariance, TARGET.covariance)


def test_zero_radius_matches_individual_test_without_interpolation_or_adjustment():
    target = MomentTargets([0.], [[1.]], ("m",))
    # 2.1 is rejected at 5% but would survive a Bonferroni correction.
    frame = pd.DataFrame({"m": [0., 2.1, 0.]}, index=pd.Index([-1., 0., 1.], name="theta"))
    out = test_moment_candidates(target, frame, source="exact")
    assert out.inner.tolist() == out.outer.tolist() == [-1., 1.]
    assert out.unresolved.empty and out.to_frame().kind.eq("sensitivity").all()
    for value, result in zip(frame.m, out.tests):
        direct = moment_restriction_test(target, [value])
        assert result.accepted is direct.accepted
        assert result.pvalue_lower == result.pvalue_upper == direct.pvalue
        assert result.statistic_lower == result.statistic_upper == direct.statistic
    assert test_moment_candidates(target, frame.iloc[[1]], source="exact").outer.empty


def test_model_failures_preserve_the_rest_and_their_original_values():
    frame = pd.DataFrame({"assets": [1., np.inf, np.nan, 1e300, 1., -np.inf],
                          "mpc": [-.5, 1., -.5, 1., pd.NA, -.5]}, index=list("abcdef"))
    out = test_moment_candidates(TARGET, frame, source="solver")
    assert out.outer.tolist() == list("abcdef")
    assert out.inner.tolist() == ["a"]
    table = out.to_frame()
    assert table.loc["d", "status"] == "unresolved_numeric_range"
    assert table.loc[list("bcef"), "point_status"].eq("nonfinite_moments").all()
    assert table.loc[list("bcdef"), ["accepted", "point_accepted", "pvalue"]].isna().all().all()
    assert np.isposinf(out.predictions.loc["b", "assets"])
    assert np.isneginf(out.predictions.loc["f", "assets"])
    assert np.isnan(out.predictions.loc["e", "mpc"])
    failed = test_moment_candidates(TARGET, frame.iloc[[4]].astype("Float64"), source="solver")
    assert failed.unresolved.tolist() == ["e"]


def test_singular_covariance_keeps_all_candidates():
    frame, _ = _panel()
    target = MomentTargets(TARGET.values, np.ones((2, 2)), TARGET.labels)
    out = test_moment_candidates(target, frame.dropna(), source="measured")
    assert out.inner.empty
    pd.testing.assert_index_equal(out.outer, frame.dropna().index)
    pd.testing.assert_index_equal(out.unresolved, out.outer)
    assert out.to_frame().status.eq("unresolved_covariance").all()


def test_results_own_evidence_and_reports_preserve_parameter_labels():
    frame, radius = _panel()
    raw = frame.copy()
    out = test_moment_candidates(TARGET, frame, radius=radius, source="stress")
    frame.iloc[0, :] = 8.
    frame.index.names = ["other", "names"]
    radius.iloc[:] = 1.
    copy = out.predictions
    copy.iloc[0, :] = 9.
    out.to_frame().index.names = ["changed", "labels"]
    pd.testing.assert_frame_equal(out.predictions, raw)
    assert out.to_frame().radius.iloc[0] == .2
    assert out.inner.names == ["beta", "alpha"]
    for text in (out.to_markdown(), out.to_latex(), out.to_typst()):
        assert "beta" in text and "0.98" in text and "stress" in text


def test_candidate_identifiers_and_moment_order_are_checked():
    frame, _ = _panel()
    for bad in (frame.iloc[0:0], pd.concat([frame, frame]), frame.iloc[:, ::-1],
                frame.rename(columns={"mpc": "assets"}), frame.drop(columns="mpc"),
                frame.assign(other=1.), frame.rename(index={.98: None}, level="beta"),
                frame.rename(index={.5: np.inf}, level="alpha"),
                frame.set_axis(["a", "b", "c", "d", "e", " "])):
        with pytest.raises(ValueError):
            test_moment_candidates(TARGET, bad, source="stress")


@pytest.mark.parametrize("value", [True, 1j, "1", pd.Timestamp("2020-01-01")])
def test_no_conversion_of_non_numeric_predictions(value):
    frame, _ = _panel()
    with pytest.raises(ValueError, match="numeric"):
        test_moment_candidates(TARGET, frame.assign(mpc=value), source="test")


def test_radii_must_be_valid_and_aligned_before_testing():
    frame, r = _panel()
    for bad in (r[::-1], r.iloc[:-1], r.reset_index(drop=True), r.to_numpy(),
                r.rename_axis(["alpha", "beta"]),
                r.mask(r == .1), -r, np.inf, True):
        with pytest.raises(ValueError, match="radius"):
            test_moment_candidates(TARGET, frame, radius=bad, source="stress")
    for invalid in ({"source": ""}, {"kind": "certified"}, {"alpha": 1.}, {"calibration": "normal"}):
        with pytest.raises(ValueError):
            test_moment_candidates(TARGET, frame, **({"source": "stress"} | invalid))
