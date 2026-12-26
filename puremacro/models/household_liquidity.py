"""Reported household balances under three definitions on a fixed SCF sample.

These survey tabulations are repeated cross-sections. No family is tracked over
time. The food measure covers food at home and the balances are gross.
"""

from __future__ import annotations

import hashlib
from importlib.resources import files

import numpy as np
import pandas as pd

from .observed_consumption import _read

__all__ = ["liquidity_profile", "liquidity_overlap"]

_YEARS = tuple(range(2004, 2023, 3))
_MEASURES = ("checking", "deposits", "deposits_cd")


def _table(year: int | None, measure: str) -> pd.DataFrame:
    if not isinstance(measure, str) or measure not in _MEASURES:
        raise ValueError("measure must be checking, deposits or deposits_cd")
    if year is not None and (not isinstance(year, (int, np.integer)) or year not in _YEARS):
        raise ValueError(f"choose a survey year in {_YEARS}")
    frame, source = _read("liquidity")
    baseline = files("puremacro.models").joinpath("_observed").joinpath("scf_sources.json")
    if source["scf_sources_sha256"] != hashlib.sha256(baseline.read_bytes()).hexdigest():
        raise ValueError("SCF checking receipt differs from the liquidity reference")
    keys = ["year", "measure", "quintile"]
    expected = pd.MultiIndex.from_product([_YEARS, _MEASURES, range(1, 6)], names=keys)
    frame = frame.set_index(keys).sort_index()
    if not frame.index.equals(expected) or not np.isfinite(frame.to_numpy()).all():
        raise ValueError("incomplete SCF balance comparison")
    shares = frame[["mass", "food_share", "balance_share"]]
    totals = shares.groupby(level=["year", "measure"]).sum()
    if ((frame < 0).any().any() or not np.allclose(totals, 1, atol=1e-9, rtol=0)
            or not np.allclose(shares.mass, .2, atol=1e-9, rtol=0)
            or (frame.overlap_lower > frame.overlap_upper).any()
            or (frame.overlap_upper > 1).any()):
        raise ValueError("inconsistent SCF shares or overlap bounds")
    common = frame[["households", "checking_sample", "retained", "retained_weight"]]
    if (common.groupby(level="year").nunique().ne(1).any().any()
            or (common.retained > common.checking_sample).any()
            or (common.checking_sample > common.households).any()
            or not common.retained_weight.between(0, 1).all()):
        raise ValueError("SCF samples differ across balance definitions")
    answer = frame.xs(measure, level="measure")
    if year is not None:
        answer = answer.loc[int(year)]
    answer = answer.copy()
    answer.attrs.update(sources=source, measure=measure)
    return answer


def liquidity_profile(year: int | None = None, *, measure: str = "deposits") -> pd.DataFrame:
    """Weighted quintiles of reported balances in a common complete-case sample.

    Choose a triennial SCF year from 2004 to 2022 or omit it to stack waves.
    Checking is gross checking. Deposits add savings-grid categories 1, 4, 6
    and 12, which include some pooled public categories. Deposits_cd also
    includes the CD question. Restricted educational balances are excluded.

    Quintiles split exact ties proportionally. Food is annualized food at home.
    Both means are in survey-year dollars. The family counts, retained weight
    (relative to all families) and zero-balance share (relative to retained
    families) are wave totals. Checking_sample counts the original scf_profile
    sample before adding the savings and CD screens. Effective_n is the Kish
    count based on the assigned family weights. See attrs["sources"] for
    source hashes, exclusions and measurement details.
    """
    return _table(year, measure).drop(columns=["overlap_lower", "overlap_upper"])


def liquidity_overlap(year: int | None = None, *, measure: str = "deposits") -> pd.DataFrame:
    """Bound membership shared with the same numbered checking quintile.

    Each value is relative to that checking quintile's weight. For a family
    with weight w split between groups, let a and b be its assigned weights
    in the two rankings for a given quintile. Its common weight lies between
    max(0, a + b - w) and min(a, b). Sum across families before normalizing.
    Comparing checking with itself gives identity by construction.

    These are per-quintile bounds for fractional ties, not confidence bands
    or changes over time. The bounds need not be jointly attainable.
    """
    return _table(year, measure)[["overlap_lower", "overlap_upper"]]
