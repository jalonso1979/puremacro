"""Public Polynomial Adjustment Cost (PAC) modeling and estimation interface.

Exposes Pure-Python structural PAC companion expectation solvers, ``pac_target_info``
target decomposition metadata, read-only compatibility inspection, and observed-panel
estimation via Nonlinear Least Squares (``estimate_pac_nls``) and Iterative OLS
(``estimate_pac_iterative_ols``).
"""
from __future__ import annotations

from ._pac import (
    PACFit,
    PACSolution,
    PACTargetComponent,
    PACTargetInfo,
    estimate_pac_iterative_ols,
    estimate_pac_nls,
    inspect_pac,
    read_pac,
    run_pac,
)

__all__ = [
    "PACFit",
    "PACSolution",
    "PACTargetComponent",
    "PACTargetInfo",
    "estimate_pac_iterative_ols",
    "estimate_pac_nls",
    "inspect_pac",
    "read_pac",
    "run_pac",
]
