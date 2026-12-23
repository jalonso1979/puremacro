"""Panel LP with two-way FE + Driscoll-Kraay (1998) HAC SE.

Thin wrapper over the shared engine in
:mod:`puremacro.lp._panel_helpers`. Driscoll-Kraay is robust to
heteroskedasticity, autocorrelation, and cross-sectional dependence;
default lag truncation L = max(1, ⌊4·(T/100)^(2/9)⌋), with T the number of
periods.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import pandas as pd

from ._panel_helpers import (
    as_panel_index,
    kernel_small_sample,
    make_dk_se_fn,
    panel_lp_horizon_loop,
)
from ._common import (
    _DEFAULT_ALPHA_10,
    _DEFAULT_HORIZONS_21,
    _DEFAULT_N_LAGS_2,
    resolve_lp_kwargs,
)


def panel_lp_dk(
    df_wide: pd.DataFrame,
    y: str,
    x: str,
    horizons: Iterable[int] = _DEFAULT_HORIZONS_21,
    n_lags: int = _DEFAULT_N_LAGS_2,
    controls: Sequence[str] = (),
    alpha: float = _DEFAULT_ALPHA_10,
    entity_level: str = "code",
    time_level: str = "date",
    *,
    lags: int | None = None,
    horizon: int | None = None,
    ci: float | None = None,
    unit_col: str | None = None,
    time_col: str | None = None,
    time_lags: int | None = None,
    small_sample_correction: bool = True,
    allow_index_gaps: bool = False,
) -> pd.DataFrame:
    """Two-way FE panel LP with Driscoll-Kraay HAC SE.

    ``df_wide`` is either indexed by a ``(entity, time)`` MultiIndex (level
    names ``entity_level`` / ``time_level``) or a long-form frame whose
    entity and time identifiers are the columns ``unit_col`` / ``time_col``
    (which then override ``entity_level`` / ``time_level``). Same
    ``horizon`` / ``lags`` / ``ci`` aliases as :func:`panel_lp`.

    ``time_lags`` sets the Bartlett bandwidth; ``None`` uses
    ``max(1, floor(4 (T/100)^(2/9)))`` at every horizon. A wider bandwidth allows
    for more serial correlation, but in short panels it also makes the estimated
    variance smaller on average, so compare a few values.

    With ``small_sample_correction=True`` the variance is multiplied by
    ``N/(N-K)``, where ``K`` counts the slopes and the absorbed entity and period
    effects, and the bands use t critical values with ``T-1`` degrees of freedom.
    ``False`` returns the uncorrected variance with normal critical values, as in
    version 7.1.1 and earlier.

    ``allow_index_gaps`` is described in :func:`panel_lp`.

    Returns LPResult (subclass of DataFrame) with columns ``[h, beta, se, t, lo, hi]``.
    """
    horizons, n_lags, alpha = resolve_lp_kwargs(
        horizons, n_lags, alpha, lags=lags, horizon=horizon, ci=ci, name="panel_lp_dk", strict_aliases=True)
    df_wide, entity_level, time_level = as_panel_index(
        df_wide, entity_level=entity_level, time_level=time_level,
        unit_col=unit_col, time_col=time_col, func="panel_lp_dk")

    return panel_lp_horizon_loop(
        df_wide,
        y=y, x=x,
        horizons=horizons,
        n_lags=n_lags,
        controls=controls,
        alpha=alpha,
        entity_level=entity_level,
        time_level=time_level,
        se_fn=make_dk_se_fn(time_lags),
        small_sample=kernel_small_sample if small_sample_correction else None,
        allow_index_gaps=allow_index_gaps,
        func="panel_lp_dk",
        cov_type="driscoll-kraay",
        bandwidth=time_lags,
    )


__all__ = ["panel_lp_dk"]
