"""Trailing effective spread estimates from daily trading ranges."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._research import integer
from .execution import _panel

__all__ = ["edge_spread"]


def _edge(o, h, l, c):
    """EDGE moments on complete log-price panels, time on the last axis."""
    mid = (l + h) * .5
    start, end = o[..., 1:], c[..., :-1]
    today, yesterday = mid[..., 1:], mid[..., :-1]
    # A period with one unchanged price carries no new information.
    moved = (h[..., 1:] != l[..., 1:]) | (l[..., 1:] != end)
    count = moved.sum(axis=-1, keepdims=True)

    def frequency(price, left, right):
        return ((moved & (price != left)).mean(axis=-1, keepdims=True)
                + (moved & (price != right)).mean(axis=-1, keepdims=True))

    opening = frequency(start, l[..., 1:], h[..., 1:])
    closing = frequency(end, l[..., :-1], h[..., :-1])
    usable = (count >= 2) & (opening > 0) & (closing > 0)

    def center(change):
        return change - moved * change.sum(axis=-1, keepdims=True) / np.maximum(count, 1)

    overnight = start - end
    first = center(today - start) / np.where(usable, opening, 1.)
    last = (end - yesterday) / np.where(usable, closing, 1.)
    # Two estimates of the squared full spread, weighted by inverse variance.
    pairs = -4 * np.stack((first * (start - yesterday) + last * center(today - end),
                            first * overnight + last * center(overnight)))
    v, w = pairs.var(axis=-1)
    weight = np.divide(w, v + w, out=np.full_like(w, .5), where=(v + w) > 0)
    a, b = pairs.mean(axis=-1)
    return np.where(usable[..., 0], weight * a + (1 - weight) * b, np.nan)


def edge_spread(
    open_prices: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame,
    *, window: int = 60, signed: bool = False,
) -> pd.DataFrame:
    """Estimate the full effective spread as a fraction of price, by asset.

    Ardia, Guidotti and Kroencke (JFE 2024, doi:10.1016/j.jfineco.2024.103916).
    Use aligned daily OHLC panels on a common share basis. Each row includes
    that day's close and the previous window-1 sessions. Insert missing bars
    explicitly. Incomplete or unidentified windows yield NaN. A missing session
    omitted from all four indices cannot be detected.

    The default takes the square root of the absolute squared estimate.
    signed=True preserves its sign to diagnose negative sampling estimates.
    A value of .001 corresponds to 10 bps for the full spread. This is a
    trailing estimate, not a tradable quote. Lag before same-close trading.
    """
    n = integer(window, "window", 3)
    if not isinstance(signed, (bool, np.bool_)):
        raise ValueError("signed must be boolean")
    op = _panel(open_prices, "open_prices")
    panels = [op, _panel(high, "high", op), _panel(low, "low", op), _panel(close, "close", op)]
    o, h, l, c = (panel.to_numpy() for panel in panels)
    if np.any((l <= 0) | (l > np.minimum(o, c)) | (h < np.maximum(o, c))):
        raise ValueError("require positive OHLC prices with open and close inside [low, high]")
    out = np.full(op.shape, np.nan)
    if n <= len(op):
        # Keep working memory bounded for long market histories.
        windows = [np.lib.stride_tricks.sliding_window_view(np.log(x), n, axis=0)
                   for x in (o, h, l, c)]
        batch = max(1, 200_000 // (n * op.shape[1]))
        for i in range(0, len(op) - n + 1, batch):
            squared = _edge(*(x[i:i+batch] for x in windows))
            spread = np.sqrt(np.abs(squared))
            out[i+n-1:i+n-1+batch] = np.copysign(spread, squared) if signed else spread
    return pd.DataFrame(out, index=op.index, columns=op.columns)
