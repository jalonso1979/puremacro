"""puremacro.fetch — public-data fetchers.

Exposes fetchers for major macro/financial data sources, all going
through the unified :mod:`puremacro._http` helpers (UA override,
one-shot SSL fallback, 30s default timeout). Each fetcher returns a
``pandas`` object suitable for direct use in VAR / LP estimation.

Public API
----------
- :func:`fetch_fred`        — FRED public CSV (no API key needed)
- :func:`fetch_fred_alfred` — ALFRED real-time vintages (one series)
- :func:`alfred_vintages`   — every archived edition of one ALFRED series
- :func:`vintage_panel`     — one-call cross-country panel of published
                              editions, across six real-time providers
- :func:`vintage_catalog`   — which series backs which (country, variable)
- :func:`qna_long_panel`    — the OECD spine extended backwards per country by
                              ratio-splicing archived national vintages onto it
                              (Spain to 1970, Japan to 1955)
- :func:`qna_panel`         — one-call cross-country quarterly national accounts
                              (nominal SA levels + implicit deflators, OECD QNA)
- :func:`qna_labor`         — the QNA labour block alone (employment, hours)
- :func:`qna_countries`     — every reference area that flow actually covers
- :func:`qna_rebase`        — put every country on one price reference year
- :func:`qna_identity`      — score all three GDP identities the panel carries
- :func:`qna_contributions` — component contributions to real GDP growth
- :func:`fetch_xrate_monthly` — OECD nominal exchange rates (LCU per USD), monthly
- :func:`sdmx_get`          — generic SDMX-CSV (OECD, Eurostat, ECB, IMF SDMX Central)
- :func:`oecd_sdmx_instrument` — convenience wrapper that returns
                                 :class:`puremacro.instruments.Instrument` directly
- :func:`fetch_wdi_emissions` — World Bank WDI greenhouse gas emissions indicators
- :func:`fetch_oecd_ghg`     — OECD SDMX Air Emissions Inventory sectoral breakdowns
- :func:`fetch_emissions_panel` — unified cross-country emissions panel
- :func:`fetch_energy_transition` — primary energy consumption and electricity by source
- :func:`fetch_commodity_benchmarks` — standardized global commodity benchmark prices and indices
- :func:`fetch_sovereign_yields` — sovereign bond yields (10Y, 2Y)
- :func:`fetch_policy_rates` — central bank policy rates
- :func:`fetch_bis_macroprudential` — BIS credit-to-GDP gap, total credit, and property prices
- :func:`fetch_financial_conditions` — financial conditions indicators and credit risk spreads
- :func:`compute_sovereign_spreads` — sovereign risk and term spreads
- :func:`wdi_panel` — World Bank WDI annual panel, 217 economies from 1960
- :func:`ana_panel` — OECD annual national accounts, the annual twin of qna_panel
- :func:`qna_sector_gfcf` — OECD quarterly GFCF by sector, population, LFS and vacancies
- :func:`stes_panel` — OECD monthly panel: production, prices, rates, labour, confidence
- :func:`eurostat_get` — Eurostat annual/quarterly accounts and monthly indicators
- :func:`imf_get` — IMF data portal (api.imf.org): accounts, CPI, rates, EER, PCPS, WEO, ICSD
- :func:`bis_get` — BIS: effective exchange rates, policy rates, credit, property prices
- :func:`rates_panel` — monthly money-market rates, 10-year yields, stocks, commodities
- :func:`ilostat_panel` — ILOSTAT labour panel (annual, quarterly, monthly; modelled estimates)
- :func:`fetch_pwt` — Penn World Table 11.0 and Maddison Project Database 2023

Discovery and microdata
-----------------------
- :mod:`puremacro.fetch.registry` — every source with its auth, terms and
  loader: ``registry.sources("micro")``, ``registry.load("fed.scf")``
- :mod:`puremacro.fetch.micro`    — survey microdata (ACS PUMS, CPS, SCF)
  returned with weights and a replicate-variance design

For API-key-requiring FRED via the JSON endpoint, see
:func:`puremacro.instruments.external.load_fred`.
"""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from puremacro._lazy_init import bind_lazy_exports

if TYPE_CHECKING:
    from ._classic import fetch_fred, fetch_fred_alfred
    from .bis import BIS_SERIES, bis_countries, bis_eer, bis_get, bis_meta, bis_panel
    from .commodities import fetch_commodity_benchmarks
    from .emissions import fetch_emissions_panel, fetch_oecd_ghg, fetch_wdi_emissions
    from .energy_transition import fetch_energy_transition
    from .eurostat import (
        eurostat_codes,
        eurostat_get,
        eurostat_meta,
        eurostat_monthly_panel,
        eurostat_na_panel,
    )
    from .financial import (
        compute_sovereign_spreads,
        fetch_bis_macroprudential,
        fetch_financial_conditions,
        fetch_policy_rates,
        fetch_sovereign_yields,
    )
    from .freshness import (
        FRESHNESS_STATUSES,
        SUPPORTED_CONNECTOR_COHORT,
        FreshnessReport,
        RateBudget,
        connector_freshness_report,
        write_freshness_report,
    )
    from .ilostat import ILOSTAT_VARS, ilostat_meta, ilostat_panel
    from .imf import (
        imf_dataflows,
        imf_get,
        imf_icsd,
        imf_labour_panel,
        imf_meta,
        imf_monthly_panel,
        imf_nea_panel,
        imf_pcps,
        imf_weo,
    )
    from .jolts import fetch_jolts
    from .labor import (
        fetch_labor_panel_union,
        fetch_oecd_lfs_panel,
        fetch_sectoral_panel_union,
    )
    from .labor_eurostat import fetch_eurostat_lfs_panel
    from .labor_ilostat import fetch_ilostat_lfs_panel, fetch_ilostat_sectoral_panel
    from .longpanel import (
        KNOWN_GAPS as LONG_PANEL_KNOWN_GAPS,
        LONG_PANEL_SOURCES,
        long_panel_residual,
        qna_long_panel,
    )
    from .oecd_ana_activity import (
        ANA_ACTIVITIES,
        ANA_LABOR,
        ANA_LABOR_UNITS,
        ana_by_activity,
        ana_hours_wedge,
        ana_meta,
        chain_volume,
    )
    from .oecd_ana_panel import ana_countries, ana_panel, ana_panel_meta
    from .oecd_fx import fetch_xrate_monthly
    from .oecd_qna_extras import (
        oecd_lfs_panel,
        oecd_vacancies,
        qna_extras_meta,
        qna_population,
        qna_sector_gfcf,
    )
    from .oecd_qna_panel import (
        QNA_ACTIVITIES,
        QNA_AGGREGATES,
        QNA_ASSETS,
        QNA_COMPONENTS,
        QNA_DURABILITY,
        QNA_INCOME,
        QNA_LABOR,
        QNA_LABOR_ACTIVITIES,
        QNA_LABOR_UNITS,
        QNA_VA_ADDITIVE,
        QNA_VA_MEMO,
        qna_countries,
        qna_labor,
        qna_meta,
        qna_panel,
    )
    from .oecd_qna_tools import (
        APPROACH_GDP,
        IDENTITY_TERMS,
        INCOME_TERMS,
        OUTPUT_TERMS,
        qna_contributions,
        qna_identity,
        qna_rebase,
    )
    from .oecd_stes_panel import STES_CONCEPTS, stes_meta, stes_panel
    from .pwt import fetch_maddison, fetch_pwt, pwt_variables
    from .qna_vintages import (
        QNAVintagePanel,
        fetch_qna_vintages,
        get_qna_vintage_catalog,
    )
    from .rates import (
        commodity_prices_monthly,
        ecb_get,
        fetch_fred_many,
        rates_panel,
        stock_index_monthly,
    )
    from .realtime import (
        VINTAGE_SEMANTICS,
        VintagePanel,
        alfred_vintages,
        available_providers,
        drop_unadjusted_editions,
        seasonal_signature,
        vintage_catalog,
        vintage_panel,
    )
    from .sdmx import oecd_sdmx_instrument, sdmx_get
    from .subnational import (
        build_eurostat_nuts2_panel,
        build_mexico_state_panel,
        load_mx_state_centroids,
    )
    from .vacancies_eurostat import fetch_eurostat_vacancies
    from .wdi import WDI_INDICATORS, wdi_countries, wdi_meta, wdi_panel

__all__ = [
    "fetch_fred",
    "fetch_fred_alfred",
    "alfred_vintages",
    "vintage_panel",
    "seasonal_signature",
    "drop_unadjusted_editions",
    "qna_long_panel",
    "long_panel_residual",
    "LONG_PANEL_SOURCES",
    "LONG_PANEL_KNOWN_GAPS",
    "VintagePanel",
    "vintage_catalog",
    "available_providers",
    "VINTAGE_SEMANTICS",
    "qna_panel",
    "qna_labor",
    "qna_meta",
    "ana_by_activity",
    "ana_meta",
    "ana_hours_wedge",
    "chain_volume",
    "ANA_ACTIVITIES",
    "ANA_LABOR",
    "ANA_LABOR_UNITS",
    "QNA_LABOR_ACTIVITIES",
    "qna_countries",
    "QNA_AGGREGATES",
    "qna_rebase",
    "qna_identity",
    "qna_contributions",
    "IDENTITY_TERMS",
    "OUTPUT_TERMS",
    "INCOME_TERMS",
    "APPROACH_GDP",
    "QNA_ACTIVITIES",
    "QNA_INCOME",
    "QNA_VA_ADDITIVE",
    "QNA_VA_MEMO",
    "QNA_COMPONENTS",
    "QNA_ASSETS",
    "QNA_DURABILITY",
    "QNA_LABOR",
    "QNA_LABOR_UNITS",
    "fetch_xrate_monthly",
    "fetch_qna_vintages",
    "QNAVintagePanel",
    "get_qna_vintage_catalog",
    "sdmx_get",
    "oecd_sdmx_instrument",
    "fetch_oecd_lfs_panel",
    "fetch_eurostat_lfs_panel",
    "fetch_labor_panel_union",
    "fetch_ilostat_lfs_panel",
    "fetch_ilostat_sectoral_panel",
    "fetch_sectoral_panel_union",
    "fetch_jolts",
    "fetch_eurostat_vacancies",
    "fetch_wdi_emissions",
    "fetch_oecd_ghg",
    "fetch_emissions_panel",
    "fetch_energy_transition",
    "fetch_commodity_benchmarks",
    "fetch_sovereign_yields",
    "fetch_policy_rates",
    "fetch_bis_macroprudential",
    "fetch_financial_conditions",
    "compute_sovereign_spreads",
    "wdi_panel",
    "wdi_countries",
    "wdi_meta",
    "WDI_INDICATORS",
    "ana_panel",
    "ana_countries",
    "ana_panel_meta",
    "qna_sector_gfcf",
    "qna_population",
    "oecd_lfs_panel",
    "oecd_vacancies",
    "qna_extras_meta",
    "stes_panel",
    "stes_meta",
    "STES_CONCEPTS",
    "eurostat_get",
    "eurostat_codes",
    "eurostat_na_panel",
    "eurostat_monthly_panel",
    "eurostat_meta",
    "imf_get",
    "imf_dataflows",
    "imf_nea_panel",
    "imf_monthly_panel",
    "imf_labour_panel",
    "imf_pcps",
    "imf_weo",
    "imf_icsd",
    "imf_meta",
    "bis_get",
    "bis_countries",
    "bis_panel",
    "bis_eer",
    "bis_meta",
    "BIS_SERIES",
    "rates_panel",
    "stock_index_monthly",
    "commodity_prices_monthly",
    "fetch_fred_many",
    "ecb_get",
    "ilostat_panel",
    "ilostat_meta",
    "ILOSTAT_VARS",
    "fetch_pwt",
    "fetch_maddison",
    "pwt_variables",
    "FRESHNESS_STATUSES",
    "SUPPORTED_CONNECTOR_COHORT",
    "FreshnessReport",
    "RateBudget",
    "connector_freshness_report",
    "write_freshness_report",
    "load_mx_state_centroids",
    "build_mexico_state_panel",
    "build_eurostat_nuts2_panel",
]

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    "fetch_fred": ("._classic", "fetch_fred"),
    "fetch_fred_alfred": ("._classic", "fetch_fred_alfred"),
    "sdmx_get": (".sdmx", "sdmx_get"),
    "oecd_sdmx_instrument": (".sdmx", "oecd_sdmx_instrument"),
    "fetch_oecd_lfs_panel": (".labor", "fetch_oecd_lfs_panel"),
    "fetch_labor_panel_union": (".labor", "fetch_labor_panel_union"),
    "fetch_sectoral_panel_union": (".labor", "fetch_sectoral_panel_union"),
    "fetch_eurostat_lfs_panel": (".labor_eurostat", "fetch_eurostat_lfs_panel"),
    "fetch_ilostat_lfs_panel": (".labor_ilostat", "fetch_ilostat_lfs_panel"),
    "fetch_ilostat_sectoral_panel": (".labor_ilostat", "fetch_ilostat_sectoral_panel"),
    "fetch_jolts": (".jolts", "fetch_jolts"),
    "fetch_eurostat_vacancies": (".vacancies_eurostat", "fetch_eurostat_vacancies"),
    "qna_panel": (".oecd_qna_panel", "qna_panel"),
    "qna_labor": (".oecd_qna_panel", "qna_labor"),
    "qna_meta": (".oecd_qna_panel", "qna_meta"),
    "qna_countries": (".oecd_qna_panel", "qna_countries"),
    "QNA_AGGREGATES": (".oecd_qna_panel", "QNA_AGGREGATES"),
    "QNA_ACTIVITIES": (".oecd_qna_panel", "QNA_ACTIVITIES"),
    "QNA_INCOME": (".oecd_qna_panel", "QNA_INCOME"),
    "QNA_VA_ADDITIVE": (".oecd_qna_panel", "QNA_VA_ADDITIVE"),
    "QNA_VA_MEMO": (".oecd_qna_panel", "QNA_VA_MEMO"),
    "QNA_COMPONENTS": (".oecd_qna_panel", "QNA_COMPONENTS"),
    "QNA_ASSETS": (".oecd_qna_panel", "QNA_ASSETS"),
    "QNA_DURABILITY": (".oecd_qna_panel", "QNA_DURABILITY"),
    "QNA_LABOR": (".oecd_qna_panel", "QNA_LABOR"),
    "QNA_LABOR_UNITS": (".oecd_qna_panel", "QNA_LABOR_UNITS"),
    "QNA_LABOR_ACTIVITIES": (".oecd_qna_panel", "QNA_LABOR_ACTIVITIES"),
    "ana_by_activity": (".oecd_ana_activity", "ana_by_activity"),
    "ana_meta": (".oecd_ana_activity", "ana_meta"),
    "ana_hours_wedge": (".oecd_ana_activity", "ana_hours_wedge"),
    "chain_volume": (".oecd_ana_activity", "chain_volume"),
    "ANA_ACTIVITIES": (".oecd_ana_activity", "ANA_ACTIVITIES"),
    "ANA_LABOR": (".oecd_ana_activity", "ANA_LABOR"),
    "ANA_LABOR_UNITS": (".oecd_ana_activity", "ANA_LABOR_UNITS"),
    "fetch_xrate_monthly": (".oecd_fx", "fetch_xrate_monthly"),
    "qna_rebase": (".oecd_qna_tools", "qna_rebase"),
    "qna_identity": (".oecd_qna_tools", "qna_identity"),
    "qna_contributions": (".oecd_qna_tools", "qna_contributions"),
    "IDENTITY_TERMS": (".oecd_qna_tools", "IDENTITY_TERMS"),
    "OUTPUT_TERMS": (".oecd_qna_tools", "OUTPUT_TERMS"),
    "INCOME_TERMS": (".oecd_qna_tools", "INCOME_TERMS"),
    "APPROACH_GDP": (".oecd_qna_tools", "APPROACH_GDP"),
    "fetch_qna_vintages": (".qna_vintages", "fetch_qna_vintages"),
    "QNAVintagePanel": (".qna_vintages", "QNAVintagePanel"),
    "get_qna_vintage_catalog": (".qna_vintages", "get_qna_vintage_catalog"),
    "qna_long_panel": (".longpanel", "qna_long_panel"),
    "long_panel_residual": (".longpanel", "long_panel_residual"),
    "LONG_PANEL_SOURCES": (".longpanel", "LONG_PANEL_SOURCES"),
    "LONG_PANEL_KNOWN_GAPS": (".longpanel", "KNOWN_GAPS"),
    "alfred_vintages": (".realtime", "alfred_vintages"),
    "available_providers": (".realtime", "available_providers"),
    "vintage_catalog": (".realtime", "vintage_catalog"),
    "vintage_panel": (".realtime", "vintage_panel"),
    "seasonal_signature": (".realtime", "seasonal_signature"),
    "drop_unadjusted_editions": (".realtime", "drop_unadjusted_editions"),
    "VintagePanel": (".realtime", "VintagePanel"),
    "VINTAGE_SEMANTICS": (".realtime", "VINTAGE_SEMANTICS"),
    "fetch_wdi_emissions": (".emissions", "fetch_wdi_emissions"),
    "fetch_oecd_ghg": (".emissions", "fetch_oecd_ghg"),
    "fetch_emissions_panel": (".emissions", "fetch_emissions_panel"),
    "fetch_energy_transition": (".energy_transition", "fetch_energy_transition"),
    "fetch_commodity_benchmarks": (".commodities", "fetch_commodity_benchmarks"),
    "fetch_sovereign_yields": (".financial", "fetch_sovereign_yields"),
    "fetch_policy_rates": (".financial", "fetch_policy_rates"),
    "fetch_bis_macroprudential": (".financial", "fetch_bis_macroprudential"),
    "fetch_financial_conditions": (".financial", "fetch_financial_conditions"),
    "compute_sovereign_spreads": (".financial", "compute_sovereign_spreads"),
    "wdi_panel": (".wdi", "wdi_panel"),
    "wdi_countries": (".wdi", "wdi_countries"),
    "wdi_meta": (".wdi", "wdi_meta"),
    "WDI_INDICATORS": (".wdi", "WDI_INDICATORS"),
    "ana_panel": (".oecd_ana_panel", "ana_panel"),
    "ana_countries": (".oecd_ana_panel", "ana_countries"),
    "ana_panel_meta": (".oecd_ana_panel", "ana_panel_meta"),
    "qna_sector_gfcf": (".oecd_qna_extras", "qna_sector_gfcf"),
    "qna_population": (".oecd_qna_extras", "qna_population"),
    "oecd_lfs_panel": (".oecd_qna_extras", "oecd_lfs_panel"),
    "oecd_vacancies": (".oecd_qna_extras", "oecd_vacancies"),
    "qna_extras_meta": (".oecd_qna_extras", "qna_extras_meta"),
    "stes_panel": (".oecd_stes_panel", "stes_panel"),
    "stes_meta": (".oecd_stes_panel", "stes_meta"),
    "STES_CONCEPTS": (".oecd_stes_panel", "STES_CONCEPTS"),
    "eurostat_get": (".eurostat", "eurostat_get"),
    "eurostat_codes": (".eurostat", "eurostat_codes"),
    "eurostat_na_panel": (".eurostat", "eurostat_na_panel"),
    "eurostat_monthly_panel": (".eurostat", "eurostat_monthly_panel"),
    "eurostat_meta": (".eurostat", "eurostat_meta"),
    "imf_get": (".imf", "imf_get"),
    "imf_dataflows": (".imf", "imf_dataflows"),
    "imf_nea_panel": (".imf", "imf_nea_panel"),
    "imf_monthly_panel": (".imf", "imf_monthly_panel"),
    "imf_labour_panel": (".imf", "imf_labour_panel"),
    "imf_pcps": (".imf", "imf_pcps"),
    "imf_weo": (".imf", "imf_weo"),
    "imf_icsd": (".imf", "imf_icsd"),
    "imf_meta": (".imf", "imf_meta"),
    "bis_get": (".bis", "bis_get"),
    "bis_countries": (".bis", "bis_countries"),
    "bis_panel": (".bis", "bis_panel"),
    "bis_eer": (".bis", "bis_eer"),
    "bis_meta": (".bis", "bis_meta"),
    "BIS_SERIES": (".bis", "BIS_SERIES"),
    "rates_panel": (".rates", "rates_panel"),
    "stock_index_monthly": (".rates", "stock_index_monthly"),
    "commodity_prices_monthly": (".rates", "commodity_prices_monthly"),
    "fetch_fred_many": (".rates", "fetch_fred_many"),
    "ecb_get": (".rates", "ecb_get"),
    "ilostat_panel": (".ilostat", "ilostat_panel"),
    "ilostat_meta": (".ilostat", "ilostat_meta"),
    "ILOSTAT_VARS": (".ilostat", "ILOSTAT_VARS"),
    "fetch_pwt": (".pwt", "fetch_pwt"),
    "fetch_maddison": (".pwt", "fetch_maddison"),
    "pwt_variables": (".pwt", "pwt_variables"),
    "FRESHNESS_STATUSES": (".freshness", "FRESHNESS_STATUSES"),
    "SUPPORTED_CONNECTOR_COHORT": (".freshness", "SUPPORTED_CONNECTOR_COHORT"),
    "FreshnessReport": (".freshness", "FreshnessReport"),
    "RateBudget": (".freshness", "RateBudget"),
    "connector_freshness_report": (".freshness", "connector_freshness_report"),
    "write_freshness_report": (".freshness", "write_freshness_report"),
    "load_mx_state_centroids": (".subnational", "load_mx_state_centroids"),
    "build_mexico_state_panel": (".subnational", "build_mexico_state_panel"),
    "build_eurostat_nuts2_panel": (".subnational", "build_eurostat_nuts2_panel"),
}

_COMPAT_SUBMODULES = frozenset({
    "_classic",
    "_hours",
    "_http",
    "_oecd_sdmx",
    "sdmx",
    "labor",
    "labor_eurostat",
    "ilostat",
    "labor_ilostat",
    "jolts",
    "vacancies_eurostat",
    "oecd_qna_panel",
    "oecd_ana_activity",
    "oecd_fx",
    "oecd_qna_tools",
    "qna_vintages",
    "longpanel",
    "realtime",
    "emissions",
    "energy_transition",
    "wb_pink_sheet",
    "commodities",
    "financial",
    "wdi",
    "oecd_ana_panel",
    "oecd_qna_extras",
    "oecd_stes_panel",
    "eurostat",
    "imf",
    "bis",
    "rates",
    "pwt",
    "laus",
    "freshness",
    "subnational",
})


def _extra_getattr(name: str) -> Any:
    if name == "_safe_urlopen":
        mod = importlib.import_module("._classic", __name__)
        val = getattr(mod, "_safe_urlopen")
        globals()["_safe_urlopen"] = val
        return val
    if name in _COMPAT_SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__getattr__, __dir__ = bind_lazy_exports(
    __name__,
    globals(),
    _LAZY_EXPORTS,
    extra_getattr=_extra_getattr,
)
