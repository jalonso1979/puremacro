"""Bai-Perron (1998, 2003) multiple structural breaks via dynamic programming.

Promoted from ``puremacro.tests.breaks`` to :mod:`puremacro.stat_tests.breaks` in v7.3.0
(Q6b) so that structural-break estimators participate fully in Pyodide compatibility
sweeps, public API snapshots, and coverage enforcement.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator, Mapping

import numpy as np
import pandas as pd

from puremacro.core.results import _TabularResultMixin

# Bai-Perron (2003) Table 1, sequential F 5% CV for n_regressors=1
# Indexed by ell+1 (number of breaks under the alternative).
_BP_F_CV_5PCT = {1: 8.58, 2: 7.22, 3: 5.96, 4: 4.99, 5: 4.10}


@dataclass(frozen=True)
class BaiPerronResult(_TabularResultMixin, Mapping[str, Any]):
    """Immutable result container for Bai-Perron multiple structural break tests."""

    breaks: dict[int, list[int]]
    ssrs: dict[int, float]
    selected_m: int
    max_breaks: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "breaks": {int(k): list(v) for k, v in self.breaks.items()},
            "ssrs": {int(k): float(v) for k, v in self.ssrs.items()},
            "selected_m": int(self.selected_m),
            "max_breaks": int(self.max_breaks),
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(("breaks", "ssrs", "selected_m", "max_breaks"))

    def __len__(self) -> int:
        return 4

    def _as_summary_frame(self) -> pd.DataFrame:
        rows = []
        for m in sorted(self.ssrs):
            b_list = self.breaks.get(m, [])
            rows.append({
                "m": int(m),
                "ssr": float(self.ssrs[m]),
                "breaks": ",".join(str(idx) for idx in b_list) if b_list else "(none)",
                "selected": bool(m == self.selected_m),
            })
        return pd.DataFrame(rows, columns=["m", "ssr", "breaks", "selected"])

    def summary(self) -> str:
        sel_breaks = self.breaks.get(self.selected_m, [])
        return (
            f"Bai-Perron Structural Break Test (selected_m={self.selected_m}, "
            f"max_breaks={self.max_breaks}, breaks={sel_breaks})\n"
            + self.to_markdown()
        )


def _segment_ssr(y: np.ndarray) -> np.ndarray:
    """SSR(s, t) = sum_{i=s..t-1} (y_i - mean(y[s:t]))^2 for all (s, t)."""
    T = len(y)
    csum = np.concatenate([[0.0], np.cumsum(y)])
    csum2 = np.concatenate([[0.0], np.cumsum(y ** 2)])
    ssr = np.full((T, T + 1), np.inf)
    for s in range(T):
        for t in range(s + 1, T + 1):
            n = t - s
            mean = (csum[t] - csum[s]) / n
            sumsq = csum2[t] - csum2[s]
            ssr[s, t] = sumsq - n * mean ** 2
    return ssr


def _dp_partition(ssr: np.ndarray, m: int, min_len: int) -> tuple[list[int], float]:
    """Find the optimal m-break partition (i.e., m+1 segments).

    Returns (break_dates, total_SSR).
    """
    T = ssr.shape[0]
    cost = np.full((m + 1, T + 1), np.inf)
    last = np.full((m + 1, T + 1), -1, dtype=int)
    for t in range(min_len, T + 1):
        cost[0, t] = ssr[0, t]
    for k in range(1, m + 1):
        for t in range((k + 1) * min_len, T + 1):
            for s in range(k * min_len, t - min_len + 1):
                if cost[k - 1, s] + ssr[s, t] < cost[k, t]:
                    cost[k, t] = cost[k - 1, s] + ssr[s, t]
                    last[k, t] = s
    breaks: list[int] = []
    t = T
    for k in range(m, 0, -1):
        s = int(last[k, t])
        if s < 0:
            break
        breaks.append(s)
        t = s
    breaks.reverse()
    return breaks, float(cost[m, T])


def bai_perron(
    y: Any,
    max_breaks: int = 5,
    trim: float = 0.15,
    force_m: int | None = None,
    alpha: float = 0.05,
    *,
    return_result: bool = False,
) -> dict[str, Any] | BaiPerronResult:
    """Bai-Perron multiple structural breaks for a constant-regression model."""
    y_arr = np.asarray(y, dtype=float).ravel()
    T = len(y_arr)
    min_len = max(1, int(np.floor(trim * T)))
    ssr = _segment_ssr(y_arr)

    breaks: dict[int, list[int]] = {0: []}
    ssrs: dict[int, float] = {0: float(ssr[0, T])}
    for m in range(1, max_breaks + 1):
        if (m + 1) * min_len > T:
            breaks[m] = list(breaks[m - 1])
            ssrs[m] = float(ssrs[m - 1])
            continue
        b, total = _dp_partition(ssr, m, min_len)
        breaks[m] = b
        ssrs[m] = total

    selected_m = 0
    if force_m is not None:
        selected_m = int(force_m)
    else:
        for ell in range(0, max_breaks):
            ssr_ell = ssrs[ell]
            ssr_next = ssrs[ell + 1]
            if ssr_next <= 0:
                break
            f_stat = T * (ssr_ell - ssr_next) / ssr_next
            cv = _BP_F_CV_5PCT.get(ell + 1, 4.10)
            if f_stat > cv:
                selected_m = ell + 1
            else:
                break

    if return_result:
        return BaiPerronResult(
            breaks=breaks,
            ssrs=ssrs,
            selected_m=int(selected_m),
            max_breaks=int(max_breaks),
        )
    return {
        "breaks": breaks,
        "ssrs": ssrs,
        "selected_m": int(selected_m),
        "max_breaks": int(max_breaks),
    }


def _segment_ssr_regression(y: np.ndarray, X: np.ndarray, min_len: int) -> np.ndarray:
    """SSR(s, t) of OLS y[s:t] on X[s:t] for all valid (s, t) with t-s >= min_len."""
    T, _ = X.shape
    ssr = np.full((T, T + 1), np.inf)
    for s in range(T):
        for t in range(s + min_len, T + 1):
            Xs = X[s:t]
            ys = y[s:t]
            try:
                beta, *_ = np.linalg.lstsq(Xs, ys, rcond=None)
                resid = ys - Xs @ beta
                ssr[s, t] = float(resid @ resid)
            except np.linalg.LinAlgError:
                continue
    return ssr


def bai_perron_regression(
    y: Any,
    X: Any,
    max_breaks: int = 5,
    trim: float = 0.15,
    force_m: int | None = None,
    *,
    return_result: bool = False,
) -> dict[str, Any] | BaiPerronResult:
    """Bai-Perron multiple breaks for a generic regression y = X beta + u."""
    y_arr = np.asarray(y, dtype=float).ravel()
    X_arr = np.atleast_2d(X if np.asarray(X).ndim > 1 else np.asarray(X)[:, None]).astype(float)
    T = len(y_arr)
    k = X_arr.shape[1]
    min_len = max(k + 1, int(np.floor(trim * T)))
    ssr = _segment_ssr_regression(y_arr, X_arr, min_len)

    breaks: dict[int, list[int]] = {0: []}
    ssrs: dict[int, float] = {0: float(ssr[0, T])}
    for m in range(1, max_breaks + 1):
        if (m + 1) * min_len > T:
            breaks[m] = list(breaks[m - 1])
            ssrs[m] = float(ssrs[m - 1])
            continue
        b, total = _dp_partition(ssr, m, min_len)
        breaks[m] = b
        ssrs[m] = total

    selected_m = 0
    if force_m is not None:
        selected_m = int(force_m)
    else:
        for ell in range(0, max_breaks):
            ssr_ell = ssrs[ell]
            ssr_next = ssrs[ell + 1]
            if ssr_next <= 0:
                break
            f_stat = (T - (ell + 2) * k) * (ssr_ell - ssr_next) / ssr_next
            cv = _BP_F_CV_5PCT.get(ell + 1, 4.10)
            if f_stat > cv:
                selected_m = ell + 1
            else:
                break

    if return_result:
        return BaiPerronResult(
            breaks=breaks,
            ssrs=ssrs,
            selected_m=int(selected_m),
            max_breaks=int(max_breaks),
        )
    return {
        "breaks": breaks,
        "ssrs": ssrs,
        "selected_m": int(selected_m),
        "max_breaks": int(max_breaks),
    }


__all__ = ["BaiPerronResult", "bai_perron", "bai_perron_regression"]
