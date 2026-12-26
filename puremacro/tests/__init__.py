"""Deprecated statistical-test package shim; moved to :mod:`puremacro.stat_tests` in v7.3.0.

Retained with ``DeprecationWarning`` until ``puremacro 8.0.0``.
"""
from __future__ import annotations

import warnings

from puremacro.stat_tests import (
    BaiPerronResult,
    UnitRootTestResult,
    adf_test,
    bai_perron,
    bai_perron_regression,
    dfgls_test,
    kpss_test,
    ng_perron_test,
    pp_test,
    zivot_andrews_test,
)

warnings.warn(
    "puremacro.tests is deprecated and will be removed in puremacro 8.0.0; "
    "import from puremacro.stat_tests instead.",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "BaiPerronResult",
    "UnitRootTestResult",
    "adf_test",
    "bai_perron",
    "bai_perron_regression",
    "dfgls_test",
    "kpss_test",
    "ng_perron_test",
    "pp_test",
    "zivot_andrews_test",
]
