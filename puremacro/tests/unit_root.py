"""Deprecated shim for :mod:`puremacro.stat_tests.unit_root` (will be removed in v8.0.0)."""
from __future__ import annotations

import warnings

from puremacro.stat_tests.unit_root import (
    _DF_CV,
    _DF_CV_RS,
    _DFGLS_CT_CV,
    _ERS_CBAR,
    _KPSS_CV,
    _NGPERRON_CV,
    UnitRootTestResult,
    _adf_gls_regression,
    _dfgls_ct_cv,
    _gls_detrend,
    _interpolate_pvalue,
    _mackinnon_cv,
    _select_lag_sic,
    _select_lag_sic_gls,
    adf_test,
    dfgls_test,
    kpss_test,
    ng_perron_test,
    pp_test,
    zivot_andrews_test,
)

warnings.warn(
    "puremacro.tests.unit_root is deprecated and will be removed in puremacro 8.0.0; "
    "import from puremacro.stat_tests.unit_root instead.",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "adf_test",
    "kpss_test",
    "pp_test",
    "zivot_andrews_test",
    "dfgls_test",
    "ng_perron_test",
]
