"""Multi-region subnational macroeconomic panel builders (Mexico 32-state & Eurostat NUTS-2).

Pure byte-to-tidy parsers, domain accounting validators, geographic centroids,
and ``.pmz`` cartridge workflows for non-US subnational empirical macroeconomics.
"""
from __future__ import annotations

from .eurostat_nuts2 import (
    EUROSTAT_SDMX_URL,
    EurostatNuts2AccountingReport,
    build_eurostat_nuts2_panel,
    fetch_eurostat_nuts2_flow,
    is_nuts2_code,
    parse_eurostat_nuts2_sdmx_csv,
    validate_eurostat_nuts2_accounting,
)
from .mexico_inegi import (
    INEGI_BIE_STATE_URL,
    MX_STATE_CODES,
    MexicoAccountingReport,
    build_mexico_state_panel,
    fetch_mexico_itaee_bie,
    load_mx_state_centroids,
    normalize_mx_state_code,
    parse_enoe_state_labor,
    parse_imss_formal_employment,
    parse_inegi_itaee_json,
    parse_inegi_regional_cpi_json,
    validate_mexico_state_accounting,
)

__all__ = [
    "EUROSTAT_SDMX_URL",
    "EurostatNuts2AccountingReport",
    "INEGI_BIE_STATE_URL",
    "MX_STATE_CODES",
    "MexicoAccountingReport",
    "build_eurostat_nuts2_panel",
    "build_mexico_state_panel",
    "fetch_eurostat_nuts2_flow",
    "fetch_mexico_itaee_bie",
    "is_nuts2_code",
    "load_mx_state_centroids",
    "normalize_mx_state_code",
    "parse_enoe_state_labor",
    "parse_eurostat_nuts2_sdmx_csv",
    "parse_imss_formal_employment",
    "parse_inegi_itaee_json",
    "parse_inegi_regional_cpi_json",
    "validate_eurostat_nuts2_accounting",
    "validate_mexico_state_accounting",
]
