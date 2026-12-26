"""Paired 2007–09 SCF card use, grouped by checking at the first interview.

New charges are neither total consumption nor card debt. Public SCF variables
are disclosure-protected. The screen discards flagged and unstable values but
cannot detect all edits by the survey producer.
"""

from __future__ import annotations

import hashlib
from importlib.resources import files
import io
import json

import numpy as np
import pandas as pd

__all__ = ["card_panel", "card_transitions"]

_GROUPS = ("below_1000", "at_least_1000", "all")
_STATES = ("no_card", "zero_charges", "positive")


def _tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    root = files("puremacro.models").joinpath("_observed")
    receipt = json.loads(root.joinpath("card_panel_sources.json").read_bytes())

    def load(name):
        data = root.joinpath(name).read_bytes()
        if hashlib.sha256(data).hexdigest() != receipt["csv_sha256"][name]:
            raise ValueError(f"checksum mismatch for {name}")
        return pd.read_csv(io.BytesIO(data))

    panel = load("card_panel.csv").set_index("checking")
    flows = load("card_transitions.csv").set_index(["checking", "from_state", "to_state"])
    keys = pd.MultiIndex.from_product([_GROUPS, _STATES, _STATES])
    if (tuple(panel.index) != _GROUPS or not flows.index.equals(keys)
            or not np.isfinite(panel.to_numpy()).all() or not np.isfinite(flows.to_numpy()).all()):
        raise ValueError("incomplete card panel")
    if (panel.loc["all", "families"] != receipt["stages"][-1]["retained"]
            or panel.families.iloc[:2].sum() != panel.families.iloc[2]
            or (panel.change_se <= 0).any() or not flows.share.between(0, 1).all()
            or not np.allclose(panel.charges_2009 - panel.charges_2007, panel.change, rtol=0, atol=1e-8)
            or not np.isclose(panel.change.iloc[0]-panel.change.iloc[1],
                              receipt["contrast"]["change"], rtol=0, atol=1e-8)):
        raise ValueError("inconsistent card panel totals")
    for key, row in panel.iterrows():
        cell = flows.loc[key]
        joint = cell.share.unstack()
        actual = [cell.families.sum(), cell.share.sum(), cell.contribution.sum(),
                  1-joint.loc["no_card"].sum(), 1-joint["no_card"].sum(),
                  joint.loc["positive"].sum(), joint["positive"].sum()]
        expected = [row.families, 1, row.change, row.card_2007, row.card_2009,
                    row.positive_2007, row.positive_2009]
        if not np.allclose(actual, expected, rtol=0, atol=1e-8):
            raise ValueError("card transitions do not reproduce the paired means")
    panel.attrs.update(sources=receipt, contrast=receipt["contrast"].copy())
    flows.attrs.update(sources=receipt)
    return panel, flows


def card_panel() -> pd.DataFrame:
    """Compare last-bill credit and charge card charges within linked families.

    Groups use 2007 gross checking balances in nominal dollars. The all row
    pools both groups. weight_share uses the retained panel as denominator.
    Charges include zeros for families without cards. Card and positive shares
    distinguish ownership from positive charges. Smaller, unchanged and larger
    compare 2009 charges with the same family's 2007 charges. Exceeds_income
    refers to a separate question on annual spending relative to income.

    Change is the weighted mean paired difference in survey-year dollars.
    change_se uses the Fed's published replicate weights. attrs["contrast"]
    reports the lower group's change minus the higher group's change and the
    corresponding joint standard error. See attrs["sources"] for the sample
    restrictions. Two interviews cannot identify quarterly policy responses.
    """
    return _tables()[0]


def card_transitions() -> pd.DataFrame:
    """Decompose each 2007 checking group's paired change by card-use states.

    From refers to 2007 and to refers to 2009. zero_charges includes owners
    with no bill the previous month. Shares are joint probabilities within
    each checking group, not conditional transition rates. Divide each row
    of the unstacked matrix by its sum for conditional rates. Contributions
    sum to the group's mean dollar change, including the zero-to-zero cells.
    """
    return _tables()[1]
