"""Households at the top of an asset grid, where the grid limits their saving."""
from __future__ import annotations

import warnings

from puremacro._warnings import _caller_stacklevel

# Share of households at the top of an asset grid above which the grid, and not
# the household, decides how much is saved.
TOP_MASS_LIMIT = 1e-3


def warn_if_truncated(where: str, share: float, top: float, effect: str, name: str = "a_max") -> None:
    """Warn when ``share``, the mass at the last asset node ``top``, exceeds the limit.

    ``name`` is the argument that sets the node and ``effect`` completes "The
    grid limits savings, so" with the consequence and the remedy.
    """
    if share > TOP_MASS_LIMIT:
        warnings.warn(
            f"{where}: {100 * share:.3g}% of households are at the top of the asset grid ({name}={top:g}). "
            f"The grid limits savings, so {effect}",
            RuntimeWarning,
            stacklevel=_caller_stacklevel(),
        )
