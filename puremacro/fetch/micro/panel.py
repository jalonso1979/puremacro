"""Joint category shares from repeated cross-sections with known survey designs."""
from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from puremacro._numeric_contracts import readonly_array, real_scalar
from ._design import MicroFrame, SurveyDesign, _ultimate_cluster_cov

if TYPE_CHECKING:
    from puremacro.structural import MomentTargets

__all__ = ["SurveyTimeSeriesPanel", "repeated_cross_section_panel"]


@dataclass(frozen=True, eq=False)
class SurveyTimeSeriesPanel:
    """Category probabilities and within-wave sampling covariance in input order.

    Construct with :func:`repeated_cross_section_panel`. The K categories
    partition each wave's nonmissing domain. Covariance has shape (T, K, K)
    and is singular by construction. A weights-only wave has an all-NaN
    covariance. No independence assumption is made across waves.
    """

    waves: tuple[Hashable, ...]
    categories: tuple[Hashable, ...]
    column: str
    unit: str
    sources: tuple[str, ...]
    vintages: tuple[str, ...]
    designs: tuple[SurveyDesign, ...] = field(repr=False)
    n: tuple[int, ...]
    implicates: tuple[int, ...]
    _shares: np.ndarray = field(repr=False)
    covariance: np.ndarray = field(repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_shares", readonly_array(self._shares, dtype=float))
        object.__setattr__(self, "covariance", readonly_array(self.covariance, dtype=float))

    def _table(self, values: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(values.copy(), index=pd.Index(self.waves, name="wave"),
                            columns=pd.Index(self.categories, name=self.column))

    @property
    def shares(self) -> pd.DataFrame:
        """Weighted proportions, with a row per wave and a column per category."""
        return self._table(self._shares)

    @property
    def standard_errors(self) -> pd.DataFrame:
        """Marginal design standard errors, in the same units as shares."""
        return self._table(np.sqrt(np.diagonal(self.covariance, axis1=1, axis2=2)))

    def contrast(self, coefficients: Mapping[Hashable, float]) -> pd.DataFrame:
        """Linear combination of shares and its joint standard error in each wave.

        Omitted categories have coefficient zero. For instance,
        ``panel.contrast({"poor": 1, "wealthy": -1})`` compares two shares
        using their covariance.
        """
        if (not isinstance(coefficients, Mapping) or not coefficients
                or not set(coefficients).issubset(self.categories)):
            raise ValueError("supply coefficients for one or more known categories")
        c = np.array([real_scalar(coefficients.get(k, 0), "coefficient")
                      for k in self.categories])
        # The all-ones vector is in the covariance null space. Subtract a
        # common offset before the quadratic form to avoid cancellation.
        # The most frequent coefficient keeps sparse contrasts sparse.
        centered = c - Counter(c).most_common(1)[0][0]
        var = np.einsum("i,tij,j->t", centered, self.covariance, centered)
        return pd.DataFrame({"estimate": self._shares @ c,
                             "se": np.sqrt(np.maximum(var, 0))},
                            index=pd.Index(self.waves, name="wave"))

    def moment_targets(self, wave: Hashable) -> MomentTargets:
        """Project one wave into K−1 Helmert contrasts for structural fitting.

        For model shares in the declared category order, use
        ``targets.metadata["projection_matrix"] @ model_shares``. This
        removes only the adding-up constraint. Insufficient design rank
        requires a different partition or additional data.
        """
        from puremacro.structural import MomentTargets
        from puremacro.structural.lp import helmert_basis

        i = self.waves.index(wave)
        if not self.designs[i].has_variance:
            raise ValueError("moment targets require a survey variance design")
        projection = helmert_basis(len(self.categories)).T
        cov = projection @ self.covariance[i] @ projection.T
        if np.linalg.matrix_rank(cov, hermitian=True) < len(projection):
            raise ValueError("survey covariance is rank deficient after removing adding-up")
        labels = tuple(f"{self.column}:{wave}:helmert_{j+1}" for j in range(len(projection)))
        return MomentTargets(
            projection @ self._shares[i], cov, labels, units="share contrast",
            metadata={"source": self.sources[i], "vintage": self.vintages[i],
                      "wave": wave, "unit": self.unit, "column": self.column,
                      "categories": self.categories, "method": self.designs[i].method,
                      "n": self.n[i], "implicates": self.implicates[i],
                      "projection_matrix": projection},
        )

    def summary_frame(self) -> pd.DataFrame:
        """Long estimates with provenance. n counts responding rows across implicates."""
        k = len(self.categories)
        return pd.DataFrame({
            "wave": [wave for wave in self.waves for _ in self.categories],
            "category": list(self.categories) * len(self.waves),
            "estimate": self._shares.ravel().copy(),
            "se": self.standard_errors.to_numpy().ravel(),
            "n": np.repeat(self.n, k),
            "implicates": np.repeat(self.implicates, k),
            "source": np.repeat(self.sources, k),
            "vintage": np.repeat(self.vintages, k),
            "method": np.repeat([d.method for d in self.designs], k),
        })


def _weights(data: pd.DataFrame, columns: Sequence[str], name: str) -> np.ndarray:
    block = data[list(columns)]
    if any(dtype.kind not in "iuf" for dtype in block.dtypes):
        raise ValueError(f"{name} weights must be real numeric columns")
    values = block.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f"{name} weights must be finite and nonnegative")
    return values


def _one_wave(
    frame: MicroFrame, column: str, categories: tuple[Hashable, ...],
) -> tuple[np.ndarray, np.ndarray, int, int]:
    data, d = frame.data, frame.design
    if not data.columns.is_unique or column not in data:
        raise ValueError(f"need unique columns including {column!r}")
    if len(data) == 0:
        raise ValueError("empty survey")
    codes = pd.Index(categories).get_indexer(data[column])
    if np.any((codes < 0) & data[column].notna().to_numpy()):
        raise ValueError("unknown category outside the declared categories")
    for name in (d.implicate, d.psu if d.method == "taylor" else None,
                 d.strata if d.method == "taylor" else None):
        if name is not None and data[name].isna().any():
            raise ValueError(f"missing design identifier in {name!r}")
    if d.variance_implicate is not None and d.implicate is None:
        raise ValueError("variance_implicate needs an implicate column")
    if d.method not in ("none", "taylor"):
        if not d.mse and len(d.replicate_weights) < 2:
            raise ValueError("replicate mean centring needs at least two replicates")
        names = (d.weight, *d.replicate_weights)
        if len(set(names)) != len(names):
            raise ValueError("replicate and full-sample weight names must be distinct")
        if not np.isfinite(d.scale) or d.scale <= 0:
            raise ValueError("replicate scale must be positive and finite")

    groups = (data.groupby(d.implicate, sort=False, observed=True).indices
              if d.implicate else {None: np.arange(len(data))})
    if d.variance_implicate is not None and d.variance_implicate not in groups:
        raise ValueError("missing variance implicate")
    full = _weights(data, [d.weight], "main")[:, 0]
    k = len(categories)
    estimates, within = [], []
    for imp, rows in groups.items():
        keep = codes[rows] >= 0
        domain = rows[keep]
        w = full[domain]
        total = w.sum()
        if not np.isfinite(total) or total <= 0:
            raise ValueError(f"no positive respondent weight in implicate {imp!r}")
        indicators = (codes[domain, None] == np.arange(k)).astype(float)
        theta = (w @ indicators) / total
        estimates.append(theta)
        if not d.has_variance or d.variance_implicate not in (None, imp):
            continue
        if d.method == "taylor":
            # Keep PSUs with no respondents in the stratum's PSU count.
            influence = np.zeros((len(rows), k))
            influence[keep] = (w / total)[:, None] * (indicators - theta)
            strata = data[d.strata].to_numpy()[rows] if d.strata else np.zeros(len(rows))
            psu = data[d.psu].to_numpy()[rows]
            if np.all(strata == strata[0]) and np.all(psu == psu[0]):
                raise ValueError("Taylor variance needs at least two distinct PSUs")
            within.append(_ultimate_cluster_cov(influence, strata, psu))
        else:
            reps = _weights(data.iloc[domain], d.replicate_weights, "replicate")
            totals = reps.sum(axis=0)
            if not np.isfinite(totals).all() or np.any(totals <= 0):
                raise ValueError("each replicate needs positive total respondent weight")
            draws = (reps.T @ indicators) / totals[:, None]
            deviations = draws - (theta if d.mse else draws.mean(axis=0))
            within.append(d.scale * (deviations.T @ deviations))

    m = len(estimates)
    pooled = np.mean(estimates, axis=0)
    covariance = np.mean(within, axis=0) if within else np.full((k, k), np.nan)
    if m > 1 and within:
        deviations = np.asarray(estimates) - pooled
        covariance += (1 + 1 / m) * (deviations.T @ deviations) / (m - 1)
    return pooled, covariance, int((codes >= 0).sum()), m


def repeated_cross_section_panel(
    waves: Mapping[Hashable, MicroFrame] | Iterable[tuple[Hashable, MicroFrame]],
    column: str,
    *,
    categories: Sequence[Hashable],
) -> SurveyTimeSeriesPanel:
    """Estimate a common partition across survey waves, in the supplied order.

    Pass a mapping or an iterable of (wave label, MicroFrame) pairs. All
    frames must have the same observation unit. Categories must be ordered,
    unique, nonmissing and exhaustive. A category absent from a wave has
    share zero. Missing observations are outside the estimation domain.

    Replicate weights use each design's centring and scale. Taylor designs
    aggregate weighted indicator influences by PSU within strata. With
    multiple imputations, Rubin's between-implicate term is added to the
    mean within-implicate covariance or the selected variance implicate.
    """
    if isinstance(categories, (str, bytes, set, frozenset, Mapping)):
        raise ValueError("categories must be an ordered sequence")
    labels = tuple(categories)
    if (len(labels) < 2 or not all(pd.api.types.is_scalar(c) for c in labels)
            or pd.Index(labels).hasnans or not pd.Index(labels).is_unique):
        raise ValueError("categories need at least two unique nonmissing scalar labels")
    if not isinstance(column, str) or not column.strip():
        raise ValueError("column must be a nonempty name")
    items = waves.items() if isinstance(waves, Mapping) else waves
    keys: list[Hashable] = []
    sources, vintages, designs = [], [], []
    shares, covariances, counts, implicates = [], [], [], []
    unit = None
    for key, frame in items:
        if not pd.api.types.is_scalar(key) or pd.isna(key) or key in keys:
            raise ValueError("wave labels must be unique nonmissing scalars")
        if not isinstance(frame, MicroFrame):
            raise TypeError(f"wave {key!r} must be a MicroFrame")
        if unit is not None and frame.unit != unit:
            raise ValueError("all waves must have the same observation unit")
        unit = frame.unit
        try:
            estimate, covariance, n, m = _one_wave(frame, column, labels)
        except ValueError as exc:
            raise ValueError(f"wave {key!r}: {exc}") from exc
        keys.append(key)
        sources.append(frame.source)
        vintages.append(frame.vintage)
        designs.append(frame.design)
        shares.append(estimate)
        covariances.append(covariance)
        counts.append(n)
        implicates.append(m)
        del frame  # Allow a streaming caller to free this wave before loading the next.
    if unit is None:
        raise ValueError("provide at least one survey wave")
    return SurveyTimeSeriesPanel(
        tuple(keys), labels, column, unit, tuple(sources), tuple(vintages),
        tuple(designs), tuple(counts), tuple(implicates),
        np.stack(shares), np.stack(covariances),
    )
