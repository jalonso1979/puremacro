"""Observed US capital and family wealth benchmarks for stationary models."""

from __future__ import annotations

import hashlib
from importlib.resources import files
import json

import pandas as pd

__all__ = ["wealth_targets"]

_SHA256 = "9338da5d6c12182908fc7ad3cb746a64616a03b5ade4ac887612970ac738fb36"


def wealth_targets(*, floor_negative: bool = False) -> pd.Series:
    """Return the 2022 US capital/output ratio and five SCF wealth moments.

    ``capital_output`` is PWT 11.0 capital stock divided by annual output-side
    GDP (cn/cgdpo, both at current PPPs). The other entries use family net
    worth from the Federal Reserve's Survey of Consumer Finances. Their
    units are fractions. The Gini uses population weights and the top 10%,
    top 1% and bottom 50% wealth shares split a family weight at the cutoff.
    ``nonpositive_share`` is the fraction of families with net worth <= 0.

    By default retain negative wealth. For sensitivity to a model's zero
    borrowing limit, ``floor_negative=True`` replaces negative net worth with
    zero before computing the wealth statistics. All families remain.

    The returned series has ``attrs`` with annual ``delta``, ``alpha`` (one minus
    the labor share), ``sources``, ``sensitivity`` and SCF ``standard_errors``
    and ``covariance`` keyed by moment. Estimates average the five separate
    implicate estimates. The survey covariance combines sampling uncertainty
    from 999 published replicates with between-implicate uncertainty. It
    excludes uncertainty about PWT inputs and economic specification.

    These are two separate comparisons. Family net worth includes housing,
    financial claims and debts. Equating it with productive capital, or a
    single cross-section with a stationary distribution, requires additional
    assumptions. See ``tools/reference_validation/wealth_targets.py`` to
    reproduce the aggregates without fetching data at runtime.
    """
    if not isinstance(floor_negative, bool):
        raise TypeError("floor_negative must be a bool")
    root = files("puremacro.models").joinpath("_observed")
    raw = root.joinpath("wealth_targets.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != _SHA256:
        raise ValueError("checksum mismatch for wealth_targets.json")
    receipt = json.loads(raw)
    pwt = receipt["sources"]["pwt"]["values"]
    names = receipt["scf_moments"]

    def by_name(values: list) -> dict:
        return dict(zip(names, values, strict=True))

    variant = "floor_negative" if floor_negative else "networth"
    scf = receipt[variant]
    series = pd.Series(
        {"capital_output": pwt["cn"] / pwt["cgdpo"], **by_name(scf["mean"])},
        name="USA_2022", dtype=float,
    )
    series.attrs.update(
        year=receipt["year"], country=receipt["country"],
        alpha=1 - pwt["labsh"], delta=pwt["delta"],
        sources=receipt["sources"], floor_negative=floor_negative,
        standard_errors=by_name(scf["standard_errors"]),
        covariance=by_name([by_name(row) for row in scf["covariance"]]),
        sensitivity={
            "cn/cgdpe": pwt["cn"] / pwt["cgdpe"],
            "rnna/rgdpna": pwt["rnna"] / pwt["rgdpna"],
            "networth": by_name(receipt["networth"]["mean"]),
            "floor_negative": by_name(receipt["floor_negative"]["mean"]),
        },
        caveats=(
            "Family net worth and economy-wide productive capital are distinct concepts.",
            "The 2022 cross-section can differ from a stationary distribution.",
            "SCF uncertainty excludes PWT inputs and model specification.",
        ),
    )
    return series
