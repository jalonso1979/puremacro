"""Pure-numpy two-way fixed-effects within transformation for panel LP,
plus the shared horizon-loop engine consumed by ``panel_lp`` /
``panel_lp_dk``.

Replaces linearmodels.PanelOLS(entity_effects=True, time_effects=True).
"""
from __future__ import annotations

import warnings
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import norm
from scipy.stats import t as student_t

from .._linalg import scaled_inv_xtx
from ._common import check_regular_index


def _calendar_code_positions(values: np.ndarray) -> list[pd.DatetimeIndex | np.ndarray]:
    """Time positions of numbers that write calendar periods as digits.

    Recognises ``YYYYMM``, ``YYYYMMDD``, ``YYYYQ`` and their decimal forms
    ``YYYY.MM`` and ``YYYY.Q`` (also half-years, ``YYYYH``), for years 1000 to 2999.
    Returns the possible readings, or an empty list when the numbers are none of
    these: consecutive codes are not equally spaced, because 201012 is followed by
    201101.
    """
    readings: list[pd.DatetimeIndex | np.ndarray] = []

    def split(codes: np.ndarray, base: int) -> tuple[np.ndarray, np.ndarray, bool]:
        year, sub = np.divmod(codes, base)
        return year, sub, bool(np.all((year >= 1000) & (year < 3000)))

    for scale in (1, 10, 100):
        scaled = values * scale
        codes = np.round(scaled)
        if np.max(np.abs(scaled - codes)) > 1e-6:
            continue
        if scale != 10:
            year, month, ok = split(codes, 100)
            if ok and np.all((month >= 1) & (month <= 12)):
                readings.append(12 * year + month)
        if scale != 100:
            year, sub, ok = split(codes, 10)
            if ok and np.all((sub >= 1) & (sub <= 4)):
                readings.append(4 * year + sub)
                if np.all(sub <= 2):
                    readings.append(2 * year + sub)
        if scale == 1 and split(codes, 10_000)[2]:
            text = pd.Index(codes.astype("int64")).astype(str)
            dates = pd.DatetimeIndex(pd.to_datetime(text, format="%Y%m%d", errors="coerce"))
            if not dates.isna().any():
                readings.append(dates)
    return readings


def _usual_step(steps: np.ndarray) -> float:
    """Most frequent step between consecutive periods (the smallest one in a tie)."""
    values, counts = np.unique(np.round(steps, 6), return_counts=True)
    return float(values[int(np.argmax(counts))])


def _first_uneven_step(positions: np.ndarray) -> tuple[int, float] | None:
    """Index of the first step that is not about the usual step, and the usual step.

    A missing period at least doubles a step. Smaller differences are the uneven
    length of months or rounded year fractions, not gaps.
    """
    steps = np.diff(positions)
    usual = _usual_step(steps)
    bad = np.flatnonzero((steps > 1.5 * usual * (1 + 1e-6)) | (steps < usual / 1.5 * (1 - 1e-6)))
    return (int(bad[0]), usual) if bad.size else None


def _regular_but_for_holidays(dates: pd.DatetimeIndex) -> bool:
    """Whether dates are trading days, or a calendar that holidays move by a day or two.

    Nobody is observed on a holiday, so the next trading day is the next period. A
    closure of more than five weekdays counts as a gap.
    """
    naive = dates.tz_localize(None) if dates.tz is not None else dates
    days = naive.to_numpy().astype("datetime64[D]")
    if np.any(np.diff(days) <= np.timedelta64(0, "D")):
        return False
    if _first_uneven_step(days.astype("int64").astype(float)) is None:
        return True
    sessions = np.busday_count(days[:-1], days[1:])
    return bool(
        np.all(np.is_busday(days)) and np.mean(sessions == 1) >= 0.9 and sessions.max() <= 6
    )


def _parse_text_periods(labels: pd.Index) -> pd.Index | None:
    """Numbers, ISO dates or quarters (``2010Q1``) written as text, or ``None``.

    Only a reading that keeps the order of the sorted text is accepted.
    """
    text = labels.astype(str)
    parsed: pd.Index | None = None
    if text.str.fullmatch(r"\d+(\.\d+)?").all():
        parsed = pd.Index(text.astype(float))
        if (parsed == np.round(parsed)).all():
            parsed = parsed.astype("int64")
    elif text.str.fullmatch(r"\d{4}-?Q[1-4]").all():
        parsed = pd.PeriodIndex(text.str.replace("-", ""), freq="Q")
    elif text.str.match(r"\d{4}-\d{2}").all():
        dates = pd.DatetimeIndex(pd.to_datetime(text, format="ISO8601", errors="coerce"))
        parsed = None if dates.isna().any() else dates
    return parsed if parsed is not None and parsed.is_monotonic_increasing else None


def _period_grid_gap(periods: pd.Index, func: str) -> str | None:
    """Describe the first period that every unit misses, or return ``None``.

    ``periods`` are the sorted distinct periods of the whole panel. Dates follow
    the rule of :func:`check_regular_index`, except that holidays are not gaps in
    trading days or weekly dates. Numeric periods must be about equally
    spaced, either as plain numbers or read as calendar codes such as 201012.
    Text is read as numbers, ISO dates or quarters when it can be. Other labels
    carry no distance and are not checked.
    """
    if periods.inferred_type == "string":
        parsed = _parse_text_periods(periods)
        return None if parsed is None else _period_grid_gap(parsed, func)
    if periods.inferred_type == "date":
        periods = pd.DatetimeIndex(periods)
    if isinstance(periods, (pd.DatetimeIndex, pd.PeriodIndex)):
        try:
            check_regular_index(periods, func, cumulative=False)
        except ValueError as exc:
            if isinstance(periods, pd.DatetimeIndex) and _regular_but_for_holidays(periods):
                return None
            return str(exc).split(";")[0].removeprefix(f"{func}: ")
        return None
    if len(periods) < 3 or not pd.api.types.is_numeric_dtype(periods):
        return None
    values = periods.to_numpy(dtype=float)
    uneven = _first_uneven_step(values)
    if uneven is None:
        return None
    readings = _calendar_code_positions(values)
    for reading in readings:
        if isinstance(reading, pd.DatetimeIndex):
            if _period_grid_gap(reading, func) is None:
                return None
        elif _first_uneven_step(reading) is None:
            return None
    if readings:
        first = readings[0]
        if isinstance(first, pd.DatetimeIndex):
            return _period_grid_gap(first, func)
        coded = _first_uneven_step(first)
        assert coded is not None
        i = coded[0]
        return f"period {periods[i]} is followed by {periods[i + 1]}"
    i, usual = uneven
    text = (
        f"period {periods[i]} is followed by {periods[i + 1]}, although periods are "
        f"usually {usual:g} apart"
    )
    if values[-1] >= 3000:  # not years, so the numbers may stand for dates
        text += " (if these numbers encode dates, convert them to dates or periods)"
    return text


def _numbered_by_steps(values: np.ndarray) -> np.ndarray:
    """0, 1, 2, ... for sorted distinct values, skipping a number per missing period."""
    if len(values) < 2:
        return np.zeros(len(values), dtype=np.int64)
    steps = np.diff(values)
    periods = np.maximum(np.rint(steps / _usual_step(steps)), 1.0)
    return np.concatenate(([0], np.cumsum(periods))).astype(np.int64)


def _number_periods(periods: pd.Index) -> np.ndarray:
    """Period numbers of sorted distinct labels; see :func:`period_numbers`."""
    if periods.inferred_type == "date":
        periods = pd.DatetimeIndex(periods)
    if periods.inferred_type == "string":
        parsed = _parse_text_periods(periods)
        return np.arange(len(periods)) if parsed is None else _number_periods(parsed)
    if isinstance(periods, pd.PeriodIndex):
        return _numbered_by_steps(periods.asi8.astype(float))
    if isinstance(periods, pd.DatetimeIndex):
        naive = periods.tz_localize(None) if periods.tz is not None else periods
        for freq, smallest in (("M", 1), ("D", 2)):
            pos = naive.to_period(freq).asi8.astype(float)
            if len(pos) > 1 and _usual_step(np.diff(pos)) >= smallest:
                return _numbered_by_steps(pos)
        return np.arange(len(periods))
    if not pd.api.types.is_numeric_dtype(periods):
        return np.arange(len(periods))
    values = periods.to_numpy(dtype=float)
    if len(values) > 2 and _first_uneven_step(values) is not None:
        readings = _calendar_code_positions(values)
        if readings:
            first = readings[0]
            if isinstance(first, pd.DatetimeIndex):
                return _number_periods(first)
            regular = [
                r for r in readings
                if not isinstance(r, pd.DatetimeIndex) and _first_uneven_step(r) is None
            ]
            return _numbered_by_steps(regular[0] if regular else first)
    return _numbered_by_steps(values)


def period_numbers(times: pd.Index | pd.Series) -> np.ndarray:
    """Number the periods of ``times`` so that consecutive periods differ by one.

    The usual step between the distinct labels is one period, and a longer step
    skips the numbers of the periods it jumps over: 2003Q1, 2003Q3 are 0 and 2 in
    quarterly data. Dates are measured in months, or in days when they are weekly;
    daily dates and labels without a distance are simply counted. The result is
    aligned with ``times``.
    """
    labels = pd.Index(times)
    if labels.isna().any():
        raise ValueError("the time column has missing values; drop those rows first")
    periods = pd.Index(labels.unique()).sort_values()
    return _number_periods(periods)[periods.get_indexer(labels)]


def fill_unit_gaps(df: pd.DataFrame, numbers: np.ndarray, *, func: str) -> pd.DataFrame:
    """Rows of one unit in time order, with a NaN row for each period it misses.

    ``numbers`` are the :func:`period_numbers` of the rows. The result has a
    positional index, so that ``shift(k)`` is a shift of ``k`` periods.
    """
    out = df.set_index(pd.Index(numbers)).sort_index()
    if out.index.has_duplicates:
        raise ValueError(f"{func}: a unit has several rows for the same period; aggregate them first")
    if len(out) and out.index[-1] - out.index[0] + 1 != len(out):
        bool_cols = {c: float for c in out.columns if out[c].dtype == bool}
        out = out.astype(bool_cols) if bool_cols else out
        out = out.reindex(np.arange(out.index[0], out.index[-1] + 1))
    return out.reset_index(drop=True)


def fill_panel_gaps(
    df: pd.DataFrame,
    *,
    func: str,
    allow_index_gaps: bool = False,
    strict: bool = True,
) -> pd.DataFrame:
    """Insert NaN rows for the periods that a unit misses, so that shifts are in time.

    ``df`` is sorted and indexed by ``(entity, time)``. The period grid is the set
    of periods observed for any unit; only the periods between the first and the
    last observation of a unit are inserted. A panel without interior gaps is
    returned unchanged. ``allow_index_gaps=True`` skips the check and the
    insertion, and leaves "one period" to mean "one row".

    Raises ``ValueError`` on duplicated ``(entity, time)`` rows and on missing
    labels. A period that no unit observes raises too, or only warns with
    ``strict=False`` (for callers without an ``allow_index_gaps`` argument).
    """
    if df.index.has_duplicates:
        example = df.index[df.index.duplicated()][0]
        raise ValueError(
            f"{func}: the panel has duplicated (entity, time) rows, e.g. {example!r}; "
            "aggregate or de-duplicate them before estimation."
        )
    if allow_index_gaps or len(df) == 0:
        return df
    times = df.index.get_level_values(1)
    codes, entities = pd.factorize(df.index.get_level_values(0))
    if times.isna().any() or (codes < 0).any():
        raise ValueError(f"{func}: the panel index contains missing entity or time labels")
    periods = pd.Index(times.unique()).sort_values()
    gap = _period_grid_gap(periods, func)
    if gap is not None:
        text = (
            f"{func}: {gap}, and no unit is observed in between; a lag or horizon would "
            "count that gap as one period. Add the missing periods with NaN values"
        )
        if strict:
            raise ValueError(
                text + ", or pass allow_index_gaps=True to count rows instead of periods."
            )
        warnings.warn(text + ".", UserWarning, stacklevel=3)
    pos = periods.get_indexer(times)
    new_unit = np.flatnonzero(np.diff(codes)) + 1
    inside = np.ones(len(df) - 1, dtype=bool)
    inside[new_unit - 1] = False
    if np.all(np.diff(pos)[inside] == 1):
        return df
    starts = np.concatenate(([0], new_unit))
    ends = np.concatenate((new_unit, [len(df)])) - 1
    lens = pos[ends] - pos[starts] + 1
    offset = np.repeat(np.cumsum(lens) - lens - pos[starts], lens)
    full = pd.MultiIndex.from_arrays(
        [
            pd.Index(entities).take(np.repeat(np.arange(len(lens)), lens)),
            periods.take(np.arange(int(lens.sum())) - offset),
        ],
        names=df.index.names,
    )
    bool_cols = {c: float for c in df.columns if df[c].dtype == bool}
    return (df.astype(bool_cols) if bool_cols else df).reindex(full)


def fill_panel_gaps_long(
    df: pd.DataFrame,
    *,
    entity: str,
    time: str,
    func: str,
    allow_index_gaps: bool = False,
    strict: bool = True,
) -> pd.DataFrame:
    """:func:`fill_panel_gaps` for a long frame with entity and time columns.

    Returns the frame sorted by ``(entity, time)`` with a fresh positional index.
    """
    wide = df.set_index([entity, time]).sort_index()
    out = fill_panel_gaps(wide, func=func, allow_index_gaps=allow_index_gaps, strict=strict)
    return out.reset_index()


def as_panel_index(
    df_wide: pd.DataFrame,
    *,
    entity_level: str,
    time_level: str,
    unit_col: str | None = None,
    time_col: str | None = None,
    func: str = "panel_lp",
) -> tuple[pd.DataFrame, str, str]:
    """Normalise panel input to a ``(entity, time)`` MultiIndex frame.

    Accepts either a frame already indexed by ``(entity, time)`` (the
    level *names* are taken from ``entity_level`` / ``time_level``) or,
    when ``unit_col`` / ``time_col`` are given, a **long-form** frame whose
    entity and time identifiers are ordinary columns: those columns become
    the index and their names replace ``entity_level`` / ``time_level``.
    If ``unit_col`` / ``time_col`` already name levels of a MultiIndex they
    are used as such (re-ordered to entity-first if needed).

    Returns ``(frame, entity_level, time_level)``.
    """
    df = df_wide
    if unit_col is not None or time_col is not None:
        if unit_col is None or time_col is None:
            raise ValueError(f"{func}: pass both unit_col and time_col (got one of them)")
        names = list(df.index.names) if isinstance(df.index, pd.MultiIndex) else []
        if unit_col in df.columns and time_col in df.columns:
            df = df.set_index([unit_col, time_col])
        elif unit_col in names and time_col in names:
            if names[:2] != [unit_col, time_col]:
                df = df.reorder_levels([unit_col, time_col])
        else:
            raise ValueError(
                f"{func}: unit_col={unit_col!r} and time_col={time_col!r} must both be "
                f"columns of the frame (long form) or levels of its MultiIndex; "
                f"columns are {list(df.columns)}, index levels are {names}")
        entity_level, time_level = unit_col, time_col
    elif isinstance(df.index, pd.MultiIndex) and df.index.nlevels == 2:
        names = list(df.index.names)
        if names == [time_level, entity_level] and entity_level != time_level:
            df = df.reorder_levels([entity_level, time_level])
    elif entity_level in df.columns and time_level in df.columns:
        # Long-form frame whose identifier columns carry the level names.
        df = df.set_index([entity_level, time_level])
    if not isinstance(df.index, pd.MultiIndex) or df.index.nlevels < 2:
        raise ValueError(
            f"{func}: the panel needs a two-level (entity, time) MultiIndex; for a "
            "long-form frame pass unit_col=<entity column>, time_col=<time column>")
    return df, entity_level, time_level


def _remove_two_way_means(arr: np.ndarray, entity: np.ndarray, period: np.ndarray) -> np.ndarray:
    """Residuals of each column of ``arr`` on entity and period dummies, solved exactly.

    The effects of the shorter dimension come from its normal equations once the
    means of the other are out; those of the other follow from its means.
    """
    first, second = np.unique(entity, return_inverse=True)[1], np.unique(period, return_inverse=True)[1]
    if second.max() > first.max():
        first, second = second, first
    ones = np.ones(len(arr))
    cells = sparse.csr_matrix((ones, (first, second)))
    size = np.bincount(first)[:, None]

    def total(values, codes):
        return np.column_stack([np.bincount(codes, weights=v) for v in values.T])

    def without_means(values):
        return values - (total(values, first) / size)[first]

    arr = without_means(arr)
    # Singular by construction: the effects are defined up to a constant in each
    # group of entities and periods that observations connect.
    normal = np.diag(np.bincount(second).astype(float)) - (cells.T @ cells.multiply(1.0 / size)).toarray()
    effects = np.linalg.lstsq(normal, total(arr, second), rcond=1e-12)[0]
    return without_means(arr - effects[second])


def two_way_fe_within(
    df_wide: pd.DataFrame,
    *,
    y_col: str,
    x_cols: Sequence[str],
    entity_level: str = "code",
    time_level: str = "date",
    tol: float = 1e-10,
    max_iter: int = 200,
) -> dict:
    """Project out entity and time means, then OLS on the within-projected
    data. Equivalent to linearmodels' PanelOLS with entity_effects=True,
    time_effects=True, also on unbalanced panels. The means are removed in
    turn until they no longer change. Panels in which each entity is seen in
    only a few of many periods, such as a rotating survey, need thousands of
    rounds; after ``max_iter`` of them the projection is solved exactly
    instead.

    Standard errors are cluster-robust by entity (the default for two-way
    panel models in macro/finance applications).

    Parameters
    ----------
    df_wide : pd.DataFrame
        MultiIndex (entity, time) with `y_col` and each `x_col` as columns.
    y_col : str
        Outcome column name.
    x_cols : sequence of str
        Regressor column names.
    entity_level : str, default 'code'
        Name of the entity level in the MultiIndex.
    time_level : str, default 'date'
        Name of the time level in the MultiIndex.
    tol : float
        Convergence tolerance for the iterative demeaning.
    max_iter : int
        Rounds of demeaning before the exact solution is used.

    Returns
    -------
    dict with keys:
        beta, se, t, vcov, residuals, n_obs, entity_keys, time_keys,
        X_within, y_within
    """
    cols = [y_col] + list(x_cols)
    sub = df_wide[cols].dropna().copy()
    if sub.index.nlevels < 2:
        raise ValueError("two_way_fe_within requires a (entity, time) MultiIndex")
    sub.index = sub.index.set_names([entity_level, time_level])
    arr = raw = sub.values.astype(float)
    n_rows = arr.shape[0]

    entity_idx = sub.index.get_level_values(entity_level).values
    time_idx = sub.index.get_level_values(time_level).values

    # Iterative demeaning by entity then by time, to a precision that a large variable can reach.
    limit = tol * np.maximum(1.0, np.abs(arr).max(axis=0, initial=0.0))
    for _ in range(max_iter):
        ent_means = pd.DataFrame(arr).groupby(entity_idx).transform("mean").values
        arr = arr - ent_means
        t_means = pd.DataFrame(arr).groupby(time_idx).transform("mean").values
        arr_new = arr - t_means
        if np.all(np.abs(arr_new - arr) < limit):
            arr = arr_new
            break
        arr = arr_new
    else:
        arr = _remove_two_way_means(raw, entity_idx, time_idx)

    y = arr[:, 0]
    X = arr[:, 1:]
    XtX_inv = scaled_inv_xtx(X, name="two_way_fe_within", before=raw[:, 1:])
    beta = XtX_inv @ X.T @ y
    u = y - X @ beta

    # Cluster-robust SE by entity
    score = X * u[:, None]
    S = np.zeros((X.shape[1], X.shape[1]))
    for c in np.unique(entity_idx):
        s_c = score[entity_idx == c].sum(axis=0)
        S += np.outer(s_c, s_c)
    vcov = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.diag(vcov))
    return {
        "beta": beta,
        "se": se,
        "t": beta / se,
        "vcov": vcov,
        "residuals": u,
        "n_obs": int(n_rows),
        "entity_keys": entity_idx,
        "time_keys": time_idx,
        "X_within": X,
        "y_within": y,
        "XtX_inv": XtX_inv,
    }


# ---------------------------------------------------------------------------
# Shared engine for ``panel_lp`` and ``panel_lp_dk``
# ---------------------------------------------------------------------------


def cluster_small_sample(n_obs: int, n_slopes: int, n_entities: int, n_periods: int) -> tuple[float, float]:
    """Variance factor and t degrees of freedom for entity-clustered errors.

    ``G/(G-1) * (N-1)/(N-K)`` with ``G`` entities, where ``K`` counts the slopes,
    the constant and the ``T-1`` period effects but not the entity effects, which
    are nested in the clusters. The reference distribution is t with ``G-1``
    degrees of freedom. This is the convention of Stata's ``xtreg, fe
    vce(cluster)`` with period dummies, of ``reghdfe`` and of R's ``fixest``.
    """
    dof = n_obs - n_slopes - n_periods
    if n_entities < 2 or dof <= 0:
        return float("nan"), float("nan")
    factor = n_entities / (n_entities - 1.0) * (n_obs - 1.0) / dof
    return factor, float(n_entities - 1)


def kernel_small_sample(n_obs: int, n_slopes: int, n_entities: int, n_periods: int) -> tuple[float, float]:
    """Variance factor and t degrees of freedom for Driscoll-Kraay errors.

    ``N/(N-K)`` with ``K`` counting the slopes and all the absorbed effects
    (``G + T - 1``), as ``linearmodels.PanelOLS`` does with ``debiased=True``. The
    reference distribution is t with ``T-1`` degrees of freedom, because the
    covariance is estimated from ``T`` cross-section sums. Conley errors use the
    same correction, so that they nest Driscoll-Kraay.
    """
    dof = n_obs - n_slopes - n_entities - n_periods + 1
    if n_periods < 2 or dof <= 0:
        return float("nan"), float("nan")
    return n_obs / dof, float(n_periods - 1)


SmallSampleFn = Callable[[int, int, int, int], tuple[float, float]]

SeFn = Callable[[dict], float]
"""Callable that takes the dict returned by ``two_way_fe_within`` and
returns the standard error of the focal (first) regressor."""


def _focal_cluster_se(out: dict) -> float:
    """SE of the first regressor under cluster-robust-by-entity vcov
    (already computed inside ``two_way_fe_within``)."""
    return float(out["se"][0])


def dk_bandwidth(time_keys: np.ndarray) -> int:
    """Default Bartlett bandwidth ``max(1, floor(4 (T/100)^(2/9)))`` on the number of periods."""
    return max(1, int(np.floor(4 * (len(np.unique(time_keys)) / 100) ** (2 / 9))))


def make_dk_se_fn(time_lags: int | None = None) -> SeFn:
    """``se_fn`` for Driscoll-Kraay errors with a fixed bandwidth (``None`` = default rule)."""
    if time_lags is None:
        return _focal_dk_se
    if isinstance(time_lags, bool) or int(time_lags) != time_lags or time_lags < 0:
        raise ValueError(f"time_lags must be a non-negative integer; got {time_lags!r}")
    return lambda out: _focal_dk_se(out, lags=int(time_lags))


def _focal_dk_se(out: dict, lags: int | None = None) -> float:
    """SE of the first regressor under Driscoll-Kraay (1998) HAC.

    Uses the within-projected design returned by ``two_way_fe_within``,
    avoiding the duplicate iterative demeaning that the original
    ``panel_lp_dk`` performed.
    """
    from ..inference.dk import driscoll_kraay

    X = out["X_within"]
    u = out["residuals"]
    score = X * u[:, None]
    # Driscoll-Kraay sums the scores across units FIRST and then runs
    # Newey-West on the resulting length-T time series, so the Bartlett
    # bandwidth is a rule on the number of PERIODS, not on the number of panel
    # rows. Using len(X) = N*T inflated it by N^(2/9): at T = 100 the
    # bandwidth went 7 -> 10 -> 13 as N went 10 -> 50 -> 200, so adding
    # countries changed how many quarters of autocorrelation the kernel
    # believed the data had. The cross-section cannot carry that information;
    # it has already been summed away by the time the kernel sees anything.
    # Floor, not round: `panel_dk`'s docstring states the rule as
    # L = floor(4*(T/100)^(2/9)), and `cointegration_modern._long_run_cov`
    # and `dols` both use floor. `round` disagreed with all three at, for
    # example, T = 81 (3.817 -> 4 instead of 3).
    L = dk_bandwidth(out["time_keys"]) if lags is None else lags
    S = driscoll_kraay(score, out["time_keys"], lags=L)
    XtX_inv = out["XtX_inv"]
    vcov = XtX_inv @ S @ XtX_inv
    return float(np.sqrt(np.diag(vcov))[0])


def make_conley_se_fn(
    coords,
    *,
    cutoff_km: float,
    time_lags: int | None = None,
    kernel: str = "bartlett",
    metric: str = "haversine",
):
    """Build the ``se_fn`` for ``cov_type='conley'``: Conley (1999) spatial
    HAC across entities with a Bartlett kernel in time (Hsiang 2010).

    ``coords`` gives one ``[lat, lon]`` pair per entity (DataFrame indexed by
    entity id, or a mapping). ``time_lags=None`` uses the Driscoll-Kraay
    bandwidth rule ``floor(4 (T/100)^(2/9))`` on the number of periods.
    """
    from ..spatial.hac import spatial_hac_panel_meat

    def _se(out: dict) -> float:
        X = out["X_within"]
        u = out["residuals"]
        L = dk_bandwidth(out["time_keys"]) if time_lags is None else int(time_lags)
        S = spatial_hac_panel_meat(
            X, u, coords, out["entity_keys"], out["time_keys"],
            cutoff_km, L, kernel=kernel, metric=metric,
        )
        XtX_inv = out["XtX_inv"]
        vcov = XtX_inv @ S @ XtX_inv
        return float(np.sqrt(np.diag(vcov))[0])

    return _se


def panel_lp_horizon_loop(
    df_wide: pd.DataFrame,
    *,
    y: str,
    x: str,
    horizons: Iterable[int],
    n_lags: int,
    controls: Sequence[str],
    alpha: float,
    entity_level: str,
    time_level: str,
    se_fn: SeFn,
    small_sample: SmallSampleFn | None = None,
    allow_index_gaps: bool = False,
    func: str = "panel_lp",
    cov_type: str = "cluster",
    bandwidth: int | None = None,
) -> pd.DataFrame:
    """Run the per-horizon two-way-FE panel LP with a pluggable SE
    estimator. Used by ``panel_lp`` (cluster) and ``panel_lp_dk`` (DK).

    The focal regressor is ``x`` (first column of the design after lag
    construction); ``se_fn`` receives the dict returned by
    :func:`two_way_fe_within` and returns the SE of that regressor.
    ``small_sample`` maps ``(N, slopes, entities, periods)`` to a variance factor
    and t degrees of freedom; ``None`` applies no factor and normal critical
    values. ``cov_type`` and ``bandwidth`` (``None`` = default rule) only document
    the covariance in the result.

    Lags and leads are in periods: see :func:`fill_panel_gaps`.

    Returns a DataFrame with columns ``[h, beta, se, t, lo, hi]``.
    """
    horizons = list(horizons)
    ctl = list(controls)
    z_crit = float(norm.ppf(1 - alpha / 2))

    df = df_wide.copy()
    df.index = df.index.set_names([entity_level, time_level])
    df = fill_panel_gaps(df.sort_index(), func=func, allow_index_gaps=allow_index_gaps)
    grouped = df.groupby(level=entity_level)
    for lag in range(1, n_lags + 1):
        df[f"__{x}_L{lag}__"] = grouped[x].shift(lag)
        df[f"__{y}_L{lag}__"] = grouped[y].shift(lag)
        for c in ctl:
            df[f"__{c}_L{lag}__"] = grouped[c].shift(lag)

    rows = []
    n_obs_by_h: dict[int, int] = {}
    n_entities_by_h: dict[int, int] = {}
    n_periods_by_h: dict[int, int] = {}
    bandwidth_by_h: dict[int, int] = {}
    dof_by_h: dict[int, float] = {}
    for h in horizons:
        col_dy = f"__dy_h{h}__"
        df[col_dy] = grouped[y].shift(-h) - grouped[y].shift(1)
        x_cols = [x]
        for lag in range(1, n_lags + 1):
            x_cols += [f"__{x}_L{lag}__", f"__{y}_L{lag}__"]
            for c in ctl:
                x_cols.append(f"__{c}_L{lag}__")
        for c in ctl:
            x_cols.append(c)
        sub = df[[col_dy] + x_cols].dropna()
        n_obs_by_h[int(h)] = int(len(sub))
        if sub.empty:
            rows.append({"h": h, "beta": np.nan, "se": np.nan,
                         "t": np.nan, "lo": np.nan, "hi": np.nan})
            continue
        out = two_way_fe_within(
            sub, y_col=col_dy, x_cols=x_cols,
            entity_level=entity_level, time_level=time_level,
        )
        beta_h = float(out["beta"][0])
        se_h = se_fn(out)
        n_ent = int(len(np.unique(out["entity_keys"])))
        n_per = int(len(np.unique(out["time_keys"])))
        n_entities_by_h[int(h)] = n_ent
        n_periods_by_h[int(h)] = n_per
        if cov_type != "cluster":
            bandwidth_by_h[int(h)] = (
                dk_bandwidth(out["time_keys"]) if bandwidth is None else int(bandwidth)
            )
        crit = z_crit
        if small_sample is not None:
            factor, dof = small_sample(int(out["n_obs"]), len(x_cols), n_ent, n_per)
            se_h = se_h * float(np.sqrt(factor))
            crit = float(student_t.ppf(1 - alpha / 2, dof)) if np.isfinite(dof) else np.nan
            dof_by_h[int(h)] = dof
        rows.append({
            "h": h,
            "beta": beta_h,
            "se": se_h,
            "t": beta_h / se_h if se_h > 0 else np.nan,
            "lo": beta_h - crit * se_h,
            "hi": beta_h + crit * se_h,
        })
    from ._results import LPResult

    res = LPResult(rows)
    if "h" in res.columns:
        res.index = res["h"]
    res.y_name = str(y)
    res.x_name = str(x)
    res.method = func
    res.ci_level = 1.0 - alpha
    cov_label = {
        "cluster": f"clustered by {entity_level}",
        "driscoll-kraay": "Driscoll-Kraay, Bartlett",
        "conley": "Conley, Bartlett in time",
    }[cov_type]
    if bandwidth_by_h:
        lo_b, hi_b = min(bandwidth_by_h.values()), max(bandwidth_by_h.values())
        cov_label += f"({lo_b})" if lo_b == hi_b else f"({lo_b}..{hi_b})"
    if small_sample is not None:
        cov_label += ", small-sample factor and t"
    res._set_specification({
        "estimator": func,
        "method": func,
        "y_name": str(y),
        "x_name": str(x),
        "controls": ctl,
        "n_lags": int(n_lags),
        "horizons": [int(h) for h in horizons],
        "estimand": "diff_from_t_minus_1",
        "outcome_formula": "y_{i,t+h} - y_{i,t-1}",
        "fixed_effects": ["entity", "time"],
        "entity_level": str(entity_level),
        "time_level": str(time_level),
        "cov_type": cov_type,
        "cov_summary": cov_label,
        "bandwidth_by_horizon": bandwidth_by_h,
        "small_sample_correction": small_sample is not None,
        "interval_method": "student_t_wald" if small_sample is not None else "normal_wald",
        "alpha": float(alpha),
        "ci_level": float(1.0 - alpha),
        "allow_index_gaps": bool(allow_index_gaps),
        "n_obs_by_horizon": n_obs_by_h,
        "n_entities_by_horizon": n_entities_by_h,
        "n_periods_by_horizon": n_periods_by_h,
        "t_dof_by_horizon": dof_by_h,
    })
    return res


__all__ = [
    "two_way_fe_within",
    "panel_lp_horizon_loop",
    "_focal_cluster_se",
    "_focal_dk_se",
]
