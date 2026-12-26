"""Evaluate the same issued forecasts against different editions of a series."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from .._numeric_contracts import real_scalar, real_vector
from ..inference._results import _ReportMixin
from .quantiles import score_quantiles

__all__ = ["VintageBacktestResult", "backtest_vintages"]


@dataclass(frozen=True)
class VintageBacktestResult(_ReportMixin):
    """A matched panel of forecasts indexed by (model, origin, target).

    The details table records the history size, last reference date, most
    recent vintage used, point forecast, observed values and their
    vintages. Errors are observation minus prediction. Revision is latest
    minus first. For distributional forecasts the point is the median,
    quantiles holds the full forecasts and details includes the WIS losses.

    With revision_months, fixed_cutoff is the requested anniversary and
    fixed_vintage is the last available edition by then. Rows beyond the
    archive end have fixed_censored=True, with no fixed value, edition,
    error or WIS. Their first and latest results remain in details.
    """

    details: pd.DataFrame
    quantiles: pd.DataFrame | None

    def summary(self) -> pd.DataFrame:
        """Equally weighted scores by model and evaluation vintage.

        Fixed-age comparisons use the same uncensored rows for all editions.
        In that case n_obs = n_total - n_censored. A zero count yields NaN
        for every score, with the counts and model labels preserved.
        """
        rows = []
        fixed = "fixed_censored" in self.details
        vintages = ("first", "fixed", "latest") if fixed else ("first", "latest")
        for model, group in self.details.groupby(level="model", sort=False):
            total = len(group)
            if fixed:
                group = group.loc[~group["fixed_censored"]]
            n = len(group)
            for vintage in vintages:
                errors = group[f"error_{vintage}"].to_numpy()
                row = dict(model=model, vintage=vintage, n_obs=n,
                           mean_error=np.nan, mae=np.nan, rmse=np.nan)
                if fixed:
                    row.update(n_total=total, n_censored=total - n)
                if n:
                    # Scale before squaring to keep finite large errors usable.
                    scale = np.max(np.abs(errors))
                    scaled = errors / scale if scale else errors
                    row.update(mean_error=scale * scaled.mean(), mae=scale * np.abs(scaled).mean(),
                               rmse=scale * np.sqrt(np.mean(scaled ** 2)))
                if self.quantiles is not None:
                    row["mean_wis"] = (group[f"wis_{vintage}"] / n).sum() if n else np.nan
                rows.append(row)
        return pd.DataFrame(rows).set_index(["model", "vintage"])

    def to_dataframe(self) -> pd.DataFrame:
        """Return the comparison with explicit model and vintage labels."""
        return self.summary().reset_index()

    def plot(self, *, metric: str = "mae", ax: Any = None, show: bool = False) -> Any:
        """Compare matched scores across editions for each model."""
        scores = self.summary()
        if metric not in scores or metric.startswith("n_"):
            raise ValueError(f"Unknown score {metric!r} for this backtest")
        if not scores["n_obs"].any():
            raise ValueError("No eligible forecasts for the requested revision age")
        import matplotlib.pyplot as plt

        standalone = ax is None
        if standalone:
            _, ax = plt.subplots()
        scores[metric].unstack("vintage").plot.bar(ax=ax, rot=0)
        ax.set_ylabel(metric.replace("_", " ").upper())
        if show:
            plt.show()
        return ax.figure if standalone else ax


def _dates(values: pd.Series, name: str) -> pd.Series:
    # Numeric YYYYMM codes would silently be interpreted as nanoseconds.
    kind = pd.api.types.infer_dtype(values, skipna=False)
    if kind not in {"datetime64", "datetime", "date", "string"}:
        raise ValueError(f"{name} must contain dates or ISO date strings")
    if kind == "string":
        if not values.str.fullmatch(r"\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,9})?)?)?").all():
            raise ValueError(f"{name} must contain timezone-naive ISO dates or timestamps")
        dates = pd.to_datetime(values, format="ISO8601")
    else:
        dates = pd.to_datetime(values)
    if dates.isna().any() or dates.dt.tz is not None:
        raise ValueError(f"{name} must contain timezone-naive dates without missing values")
    return dates


def _prepare_panel(panel: pd.DataFrame) -> pd.DataFrame:
    required = ["date", "vintage", "value"]
    if not panel.columns.is_unique or not set(required).issubset(panel):
        raise ValueError("panel needs distinct date, vintage and value columns")
    for label in ("country", "code", "variable", "provider", "series_id", "units"):
        if label in panel and panel[label].nunique(dropna=False) > 1:
            raise ValueError(f"Filter the panel to a single {label} before replay")
    data = panel[required].copy()
    data["value"] = real_vector(data["value"], "value")
    for name in ("date", "vintage"):
        data[name] = _dates(data[name], name)
    if data.duplicated(["date", "vintage"]).any():
        raise ValueError("Duplicate (date, vintage) observation")
    return data.sort_values(["vintage", "date"])


def _history(data: pd.DataFrame, origin: pd.Timestamp, target: pd.Timestamp,
             mode: str) -> pd.DataFrame:
    # Direct comparison also handles nanosecond cutoffs against coarser dates.
    known = data.loc[data["vintage"] <= origin]
    if mode == "edition" and not known.empty:
        known = known[known["vintage"] == known["vintage"].iloc[-1]]
    known = known[(known["date"] < target) & (known["date"] <= origin)]
    if known.empty:
        raise ValueError(f"Empty history at {origin} for target {target}")
    return known.drop_duplicates("date", keep="last").sort_values("date")


def _fixed_editions(data: pd.DataFrame, first: pd.DataFrame,
                    months: int, archive_end: Any) -> pd.DataFrame:
    """Select one outcome per target from the vintage-sorted change history."""
    if not isinstance(months, (int, np.integer)) or isinstance(months, bool) or months < 0:
        raise ValueError("revision_months must be a nonnegative integer")
    months = int(months)
    end = data["vintage"].max()
    if archive_end is not None:
        declared = _dates(pd.Series([archive_end]), "archive_end").iloc[0]
        if declared < end:
            raise ValueError("archive_end must cover every vintage in the panel")
        end = declared

    start = first["vintage"]
    try:
        cutoff = start + pd.DateOffset(months=months)
        # Month-end editions stay at month-end even after a short February.
        cutoff = cutoff.where(~start.dt.is_month_end, cutoff + pd.offsets.MonthEnd(0))
    except (ValueError, OverflowError) as exc:
        raise ValueError("revision_months exceeds the supported date range") from exc
    limit = data["date"].map(cutoff)
    available = data.loc[(data["vintage"] <= limit) & (limit <= end)]
    selected = available.drop_duplicates("date", keep="last").set_index("date")
    return pd.DataFrame({
        "revision_months": months, "archive_end": end,
        "fixed_cutoff": cutoff, "fixed_censored": cutoff > end,
        "fixed_vintage": selected["vintage"], "fixed": selected["value"],
    }, index=first.index)


def backtest_vintages(
    panel: pd.DataFrame,
    schedule: Iterable[tuple[Any, Any]],
    models: Mapping[str, Callable[[pd.Series, pd.Timestamp], float | pd.Series]],
    *,
    history: Literal["asof", "edition"] = "asof",
    revision_months: int | None = None,
    archive_end: Any = None,
) -> VintageBacktestResult:
    """Replay forecasts with only observations available at each origin.

    Supply one series with columns date (reference period), vintage
    (availability date) and finite value. Transform growth rates within
    each edition before passing the panel. To fix the evaluation cutoff,
    restrict the input to editions through that date.

    Use timezone-naive dates or ISO strings (YYYY-MM-DD, optionally with
    time). The schedule contains distinct (origin, target) pairs. A target can
    precede its origin if still unpublished. The earliest and latest observed
    editions of the target in this panel define the two evaluation values.
    Missing targets, already observed targets and empty histories raise.

    Set revision_months to a nonnegative integer for a third outcome,
    the value known that many calendar months after first publication.
    A month-end advances to another month-end. Other dates use the same
    day of month where possible and the last day otherwise, at the same
    time of day. Zero recovers the first edition. The archive ends at the
    last vintage by default. For a changes-only panel with known coverage
    beyond its last update, pass archive_end to declare that coverage.
    An anniversary after this date censors the fixed outcome and excludes
    the forecast from all summary scores, while preserving it in details.

    Each named model is called once per pair in chronological order as
    model(series, target). The Series is indexed by reference date, named
    with the origin, and restricted to dates before the target and no later
    than the origin. The default takes each date's last value known by the
    origin. Use history="edition" for only the last edition by that time.
    The model is responsible for any other data it uses. Exceptions propagate.

    Return either finite scalars from all models or Series indexed by the
    same quantile levels as required by score_quantiles. Each pair receives
    equal weight, including repeated targets at different origins.
    """
    if history not in ("asof", "edition"):
        raise ValueError("history must be 'asof' or 'edition'")
    if not models or any(not isinstance(k, str) or not k or not callable(v)
                         for k, v in models.items()):
        raise ValueError("models must map nonempty names to forecasting functions")
    data = _prepare_panel(panel)
    dates = pd.DataFrame(list(schedule), columns=["origin", "target"])
    if dates.empty:
        raise ValueError("schedule must include at least one (origin, target) pair")
    for name in dates:
        dates[name] = _dates(dates[name], name)
    if dates.duplicated().any():
        raise ValueError("duplicate (origin, target) pair in schedule")

    # Sorting by vintage first makes the truth selection and the
    # information cut independent of input row order.
    first = data.drop_duplicates("date").set_index("date")
    latest = data.drop_duplicates("date", keep="last").set_index("date")
    fixed = None
    if revision_months is not None:
        fixed = _fixed_editions(data, first, revision_months, archive_end)
    elif archive_end is not None:
        raise ValueError("archive_end requires revision_months")
    rows = []
    points: list[float] = []
    fans: list[pd.Series] = []
    for origin, target in dates.sort_values(["origin", "target"]).itertuples(index=False, name=None):
        if target not in first.index:
            raise ValueError(f"No observation for target {target}")
        if first.at[target, "vintage"] <= origin:
            raise ValueError(f"Target {target} already observed at {origin}")
        sample = _history(data, origin, target, history)
        for model, predict in models.items():
            series = pd.Series(sample["value"].to_numpy(copy=True), name=origin,
                               index=pd.DatetimeIndex(sample["date"], copy=True))
            forecast = predict(series, target)
            if isinstance(forecast, pd.Series):
                if not forecast.index.is_unique:
                    raise ValueError("Duplicate quantile levels")
                fan = pd.Series(real_vector(forecast, "forecast"),
                                index=real_vector(forecast.index, "quantile levels")).sort_index()
                if fans and not fan.index.equals(fans[0].index):
                    raise ValueError("Use a common quantile grid across forecasts")
                fans.append(fan)
            else:
                points.append(real_scalar(forecast, f"{model} prediction at {origin}"))
            if fans and points:
                raise ValueError("Use all point or all quantile forecasts in one backtest")
            rows.append(dict(
                model=model, origin=origin, target=target, n_train=len(sample),
                last_date=sample["date"].iloc[-1], last_vintage=sample["vintage"].max(),
                first=first.at[target, "value"], first_vintage=first.at[target, "vintage"],
                latest=latest.at[target, "value"], latest_vintage=latest.at[target, "vintage"],
            ))

    details = pd.DataFrame(rows).set_index(["model", "origin", "target"])
    quantiles = None
    if fans:
        quantiles = pd.DataFrame(fans, index=details.index)
        for vintage in ("first", "latest"):
            details[f"wis_{vintage}"] = score_quantiles(details[vintage], quantiles).wis
        details["prediction"] = quantiles.iloc[:, len(quantiles.columns) // 2]
    else:
        details["prediction"] = points
    details["revision"] = details["latest"] - details["first"]
    for vintage in ("first", "latest"):
        details[f"error_{vintage}"] = details[vintage] - details["prediction"]
    if not np.isfinite(details.select_dtypes("number").to_numpy()).all():
        raise ValueError("Nonfinite backtest errors or scores")
    if fixed is not None:
        details = details.join(fixed, on="target", validate="many_to_one")
        eligible = ~details["fixed_censored"]
        details["error_fixed"] = details["fixed"] - details["prediction"]
        if not np.isfinite(details.loc[eligible, "error_fixed"]).all():
            raise ValueError("Nonfinite fixed-age forecast errors")
        if quantiles is not None:
            # Assign by the full forecast index. Censored rows retain NaN.
            details["wis_fixed"] = score_quantiles(
                details.loc[eligible, "fixed"], quantiles.loc[eligible]
            ).wis if eligible.any() else np.nan
    return VintageBacktestResult(details, quantiles)
