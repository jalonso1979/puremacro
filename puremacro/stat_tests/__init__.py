"""Econometric structural-break, unit-root, and stationarity tests (:mod:`puremacro.stat_tests`).

Promoted from ``puremacro.tests`` in v7.3.0 (Q6b) to eliminate the collision between
production statistical-test estimators and unit-test directories.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from puremacro._lazy_init import bind_lazy_exports

if TYPE_CHECKING:
    from . import breaks, unit_root
    from .breaks import BaiPerronResult, bai_perron, bai_perron_regression
    from .unit_root import (
        UnitRootTestResult,
        adf_test,
        dfgls_test,
        kpss_test,
        ng_perron_test,
        pp_test,
        zivot_andrews_test,
    )

__all__ = [
    "BaiPerronResult",
    "UnitRootTestResult",
    "adf_test",
    "bai_perron",
    "bai_perron_regression",
    "breaks",
    "dfgls_test",
    "kpss_test",
    "ng_perron_test",
    "pp_test",
    "unit_root",
    "zivot_andrews_test",
]

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    "breaks": (".breaks", None),
    "unit_root": (".unit_root", None),
    "BaiPerronResult": (".breaks", "BaiPerronResult"),
    "bai_perron": (".breaks", "bai_perron"),
    "bai_perron_regression": (".breaks", "bai_perron_regression"),
    "UnitRootTestResult": (".unit_root", "UnitRootTestResult"),
    "adf_test": (".unit_root", "adf_test"),
    "kpss_test": (".unit_root", "kpss_test"),
    "pp_test": (".unit_root", "pp_test"),
    "zivot_andrews_test": (".unit_root", "zivot_andrews_test"),
    "dfgls_test": (".unit_root", "dfgls_test"),
    "ng_perron_test": (".unit_root", "ng_perron_test"),
}

__getattr__, __dir__ = bind_lazy_exports(__name__, globals(), _LAZY_EXPORTS)
