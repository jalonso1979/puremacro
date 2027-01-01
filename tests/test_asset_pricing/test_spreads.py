"""Effective spread estimates with a closed history and incomplete bars."""
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from pandas.testing import assert_frame_equal

from puremacro import asset_pricing as ap


def _bars():
    x = np.array([[10, 12, 9, 11], [11, 13, 10, 12], [12, 12, 12, 12],
                  [12, 13, 8, 9], [9.2, 11, 8, 10], [10, 13, 9, 12], [13, 15, 11, 11]])
    dates = pd.date_range("2024-01-01", periods=len(x))
    return [pd.DataFrame({"one": k, "scaled": k * 3}, index=dates) for k in x.T]


@pytest.mark.pyodide_smoke
def test_matches_bidask_2_1_5_on_complete_windows_including_a_flat_day():
    # bidask.edge(*bars[i:i+5].T, sign=True) on this constructed panel.
    panels = _bars()
    expected = [.038149077237248, .041077214131892685, -.06403081030408805]
    result = ap.edge_spread(*panels, window=5, signed=True)
    assert result.iloc[:4].isna().all().all()
    for k in result:
        assert_allclose(result[k].iloc[4:], expected, atol=1e-14)
    assert_frame_equal(result.abs(), ap.edge_spread(*panels, window=5))
    assert ap.edge_spread(*panels).isna().all().all()
    assert ap.edge_spread(*[panels[0]*0 + 10]*4, window=5).isna().all().all()


def test_gaps_do_not_shorten_windows_or_contaminate_other_assets():
    panels = _bars()
    ref = ap.edge_spread(*panels, window=3, signed=True)
    for frame in panels:
        frame.iloc[4, 1] = np.nan
        frame.iloc[-1, 0] *= 1.4
    changed = ap.edge_spread(*panels, window=3, signed=True)
    assert_frame_equal(changed.iloc[:4], ref.iloc[:4])
    assert changed.scaled.iloc[4:].isna().all()
    assert_allclose(changed.one.iloc[:-1], ref.one.iloc[:-1], equal_nan=True)
    assert_allclose(changed.one.iloc[4:6], [.02757270465797568, -.008084223934833606])


def test_reject_bad_bars_and_dates():
    o, h, l, c = _bars()
    for bad in (h * .01, h.iloc[::-1], h.iloc[:, ::-1], h * np.nan):
        with pytest.raises(ValueError):
            ap.edge_spread(o, bad, l, c)
    with pytest.raises(ValueError, match="window"):
        ap.edge_spread(o, h, l, c, window=2)
