"""Abadie, Diamond & Hainmueller (2010) Synthetic Control Method.

Delegates to :func:`puremacro.synthetic_control.synthetic_control` and returns
:class:`~puremacro.synthetic_control.SyntheticControlResult` by default.
Passing ``return_dict=True`` emits a :class:`DeprecationWarning` scheduled for
removal in ``v8.0.0`` and returns the legacy 6-key dictionary.
"""
from __future__ import annotations

from typing import Any, Dict, Sequence
import warnings

import numpy as np
import pandas as pd

from puremacro.synthetic_control import (
    SyntheticControlResult,
    synthetic_control as _canonical_synthetic_control,
)


def synthetic_control(
    Y_matrix: np.ndarray | pd.DataFrame | Sequence[Sequence[float]],
    treated_idx: int | str,
    treat_time: int | Sequence[Any],
    post_period: Sequence[Any] | None = None,
    *,
    predictors: pd.DataFrame | None = None,
    placebo: bool = False,
    return_dict: bool = False,
) -> SyntheticControlResult | Dict[str, Any]:
    """Synthetic Control Method for micro/macro policy evaluation.

    Delegates donor-weight QP optimization, optional covariate matching, and
    in-space placebo inference to :func:`puremacro.synthetic_control.synthetic_control`,
    returning a frozen :class:`~puremacro.synthetic_control.SyntheticControlResult`
    by default.

    Indexing convention (matrix form)
    ---------------------------------
    When ``treat_time`` is an integer, it is the **0-indexed row of the first
    treated period**:

    - pre-treatment (fits the weights): rows ``[0, treat_time)``
    - post-treatment (averaged into ``att_post``): rows ``[treat_time, T)``

    Alternatively, ``Y_matrix`` may be passed as a :class:`pandas.DataFrame`
    with ``treated_idx`` naming a column and ``treat_time`` / ``post_period``
    giving pre- and post-treatment index label lists directly.

    Parameters
    ----------
    Y_matrix : array-like of shape (T, N_total) or pd.DataFrame
        Panel of outcomes, rows are periods and columns are units.
    treated_idx : int or str
        0-based column index (or DataFrame column label) of the treated unit.
    treat_time : int or Sequence
        0-indexed row of the first treated period (``1 <= treat_time < T``),
        or sequence of pre-treatment index labels when ``post_period`` is given.
    post_period : Sequence, optional
        Sequence of post-treatment index labels when ``Y_matrix`` is a DataFrame
        and ``treat_time`` lists pre-treatment labels.
    predictors : pd.DataFrame, optional
        Pre-treatment covariates ``(n_predictors, n_units)`` forwarded to
        :func:`puremacro.synthetic_control.synthetic_control`.
    placebo : bool, default False
        Whether to compute leak-free in-space donor ``placebo_gaps``.
    return_dict : bool, default False
        Deprecated legacy compatibility shim. When ``True``, emits a
        :class:`DeprecationWarning` (scheduled for removal in ``v8.0.0``) and
        returns the legacy 6-key ``dict``.

    Returns
    -------
    SyntheticControlResult or dict
        :class:`~puremacro.synthetic_control.SyntheticControlResult` by default
        (which also supports backward-compatible ``res[key]`` subscripting for
        ``"weights"``, ``"y_treated"``, ``"y_synthetic"``, ``"att_path"``,
        ``"att_post"``, and ``"treat_time"``), or a plain 6-key ``dict`` when
        ``return_dict=True``.
    """
    if isinstance(Y_matrix, pd.DataFrame) and post_period is not None:
        df = Y_matrix
        if isinstance(treated_idx, (int, np.integer)) and treated_idx not in df.columns:
            treated_unit = str(df.columns[int(treated_idx)])
        else:
            if not isinstance(treated_idx, str) and treated_idx in df.columns:
                df = df.copy()
                df.columns = pd.Index([str(c) for c in df.columns])
                if predictors is not None:
                    predictors = predictors.copy()
                    predictors.columns = pd.Index([str(c) for c in predictors.columns])
            treated_unit = str(treated_idx)
        pre_labels = list(treat_time) if not isinstance(treat_time, (int, np.integer)) else list(df.index[: int(treat_time)])
        post_labels = list(post_period)
    else:
        if isinstance(Y_matrix, pd.DataFrame):
            arr = Y_matrix.to_numpy(dtype=float)
            T, N_total = arr.shape
            col_names = [str(c) for c in Y_matrix.columns]
            idx_labels = list(Y_matrix.index)
        else:
            arr = np.asarray(Y_matrix, dtype=float)
            if arr.ndim != 2:
                raise ValueError(f"Y_matrix must be 2-D of shape (T, N); got shape {arr.shape}.")
            T, N_total = arr.shape
            col_names = [f"unit_{j}" for j in range(N_total)]
            idx_labels = list(range(T))

        if isinstance(treated_idx, (int, np.integer)) and not isinstance(treated_idx, (bool, np.bool_)):
            t_col_idx = int(treated_idx)
            if t_col_idx < 0:
                t_col_idx += N_total
            if not (0 <= t_col_idx < N_total):
                raise IndexError(f"treated_idx={treated_idx} out of bounds for {N_total} units.")
            treated_unit = col_names[t_col_idx]
        elif str(treated_idx) in col_names:
            treated_unit = str(treated_idx)
        else:
            raise ValueError(f"Unknown treated_idx={treated_idx!r}.")

        if not isinstance(treat_time, (int, np.integer)) or isinstance(treat_time, (bool, np.bool_)):
            raise ValueError(f"treat_time must be an integer in [1, {T - 1}] when post_period is omitted.")
        t_split = int(treat_time)
        if not (1 <= t_split < T):
            raise ValueError(f"treat_time must satisfy 1 <= treat_time < T ({T}); got {t_split}.")

        df = pd.DataFrame(arr, index=idx_labels, columns=col_names)
        pre_labels = idx_labels[:t_split]
        post_labels = idx_labels[t_split:]

    result = _canonical_synthetic_control(
        df,
        treated_unit=str(treated_unit),
        pre_period=pre_labels,
        post_period=post_labels,
        predictors=predictors,
        placebo=placebo,
    )

    if return_dict:
        warnings.warn(
            "puremacro.causal.synthetic_control(..., return_dict=True) returning a raw "
            "dict is deprecated and will be removed in v8.0.0; use "
            "puremacro.synthetic_control.synthetic_control (returning "
            "SyntheticControlResult) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return {k: result[k] for k in result.keys()}

    return result


__all__ = ["SyntheticControlResult", "synthetic_control"]
