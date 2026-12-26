"""Deprecated shim for :mod:`puremacro.stat_tests.breaks` (will be removed in v8.0.0)."""
from __future__ import annotations

import warnings

from puremacro.stat_tests.breaks import (
    _BP_F_CV_5PCT,
    BaiPerronResult,
    _dp_partition,
    _segment_ssr,
    _segment_ssr_regression,
    bai_perron,
    bai_perron_regression,
)

warnings.warn(
    "puremacro.tests.breaks is deprecated and will be removed in puremacro 8.0.0; "
    "import from puremacro.stat_tests.breaks instead.",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ["bai_perron", "bai_perron_regression"]
