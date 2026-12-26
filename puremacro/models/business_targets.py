"""Observed US business equity and family net worth in the 2022 SCF."""

from __future__ import annotations

import hashlib
from importlib.resources import files
import json

import pandas as pd

__all__ = ["business_targets"]

_SHA256 = "74fa59daba72cef6d3d9f44937b5a633e51d628203a434af8371ee0c2e562280"


def business_targets(*, definition: str = "positive") -> pd.Series:
    """Return US family wealth statistics by business status, as fractions.

    Choose an owner definition from the 2022 Survey of Consumer Finances.

    * ``positive`` uses positive net business equity (BUS > 0), combining
      actively and passively held private businesses.
    * ``hbus`` uses reported ownership (HBUS = 1), including families
      with zero or negative business equity.
    * ``active`` uses positive actively managed equity (ACTBUS > 0).

    The nonowner group is the complement under the selected definition.
    ``owner_share`` is the fraction of families classified as owners and
    ``owner_wealth_share`` is their share of total family net worth, including
    housing, businesses and debts. The two Ginis measure inequality within
    each group. All measures retain negative net worth.

    Rank all families by net worth. Within the richest 10% and 1%,
    ``owner_fraction_top*`` measures the fraction of families classified as
    owners, while ``owner_wealth_share_top*`` gives the fraction of that
    group's wealth held by owners. Split cutoff ties proportionally.

    For ``owner_nonbusiness_share``, keep the classification fixed and
    subtract BUS from each family's net worth before computing the owners'
    wealth share. ``business_to_wealth`` is aggregate BUS divided by total
    net worth across all families under every definition.

    The series averages the estimates across the five official imputations.
    Its ``attrs`` include source archives and definitions, standard errors
    and a covariance matrix for the selected definition. Sampling error
    uses the Board's 999 published replicate weights. Rebuild offline with
    ``tools/reference_validation/business_targets.py``.
    """
    if not isinstance(definition, str):
        raise TypeError("definition must be a string")
    if definition not in ("positive", "hbus", "active"):
        raise ValueError("definition must be 'positive', 'hbus' or 'active'")
    raw = files("puremacro.models").joinpath("_observed", "business_targets.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != _SHA256:
        raise ValueError("checksum mismatch for business_targets.json")
    receipt = json.loads(raw)
    estimates = receipt[definition]

    def by_name(values: list) -> dict:
        return dict(zip(receipt["moments"], values, strict=True))

    series = pd.Series(by_name(estimates["mean"]), name="USA_2022", dtype=float)
    series.attrs.update(
        year=receipt["year"], country=receipt["country"], sources=receipt["sources"],
        definition=definition, standard_errors=by_name(estimates["standard_errors"]),
        covariance=by_name([by_name(row) for row in estimates["covariance"]]),
        sensitivity={k: by_name(receipt[k]["mean"]) for k in receipt["sources"]["scf"]["definitions"]},
        caveats=(
            "Positive equity, reported ownership and active management describe different groups.",
            "A single cross-section cannot identify entry or exit rates, patience or return risk.",
            "Subtracting business equity is an accounting comparison. It cannot identify causal effects.",
            "Standard errors cover sampling and imputation under the selected classification only.",
        ),
    )
    return series
