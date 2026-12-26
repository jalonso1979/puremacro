"""Curated cross-country, subnational, climate & financial panel builders.

PEP 562 lazy domain namespace grouping panel construction and harmonized
historical panel utilities while keeping cold-import module counts ``<= 25``
and avoiding eager optional-engine imports.
"""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from puremacro._lazy_init import bind_lazy_exports

if TYPE_CHECKING:
    from puremacro import (
        bis_neer,
        build_panel,
        build_subnational_panel,
        climate_panel,
        financial_panel,
        klems,
        long_panel,
    )
    from puremacro.bis_neer import fetch_bis_neer, fetch_bis_neer_panel
    from puremacro.build_panel import (
        build_all,
        build_all_subnational,
        build_coverage_report,
        build_sample_recipes,
        build_variable_coverage,
        compute_garch_sigma,
        load_country,
        merge_frames,
        sa_audit,
    )
    from puremacro.build_subnational_panel import (
        attach_structural_covariates,
        build_county_quarterly_panel,
        build_state_monthly_panel,
    )
    from puremacro.climate_panel import build_climate_panel
    from puremacro.financial_panel import build_financial_panel
    from puremacro.klems import load_klems_country, load_klems_panel
    from puremacro.long_panel import (
        build_g9_long_panel,
        load_klems_legacy,
        load_oecd_stan_ls,
        load_pwt10,
        splice_audit,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    # Submodule namespaces
    "bis_neer": ("puremacro.bis_neer", None),
    "klems": ("puremacro.klems", None),
    "long_panel": ("puremacro.long_panel", None),
    "build_panel": ("puremacro.build_panel", None),
    "build_subnational_panel": ("puremacro.build_subnational_panel", None),
    "climate_panel": ("puremacro.climate_panel", None),
    "financial_panel": ("puremacro.financial_panel", None),
    # BIS NEER
    "fetch_bis_neer": ("puremacro.bis_neer", "fetch_bis_neer"),
    "fetch_bis_neer_panel": ("puremacro.bis_neer", "fetch_bis_neer_panel"),
    # EU-KLEMS
    "load_klems_country": ("puremacro.klems", "load_klems_country"),
    "load_klems_panel": ("puremacro.klems", "load_klems_panel"),
    # Long G9 national-accounts splicing
    "build_g9_long_panel": ("puremacro.long_panel", "build_g9_long_panel"),
    "load_klems_legacy": ("puremacro.long_panel", "load_klems_legacy"),
    "load_oecd_stan_ls": ("puremacro.long_panel", "load_oecd_stan_ls"),
    "load_pwt10": ("puremacro.long_panel", "load_pwt10"),
    "splice_audit": ("puremacro.long_panel", "splice_audit"),
    # Cross-country macro panels
    "build_all": ("puremacro.build_panel", "build_all"),
    "build_all_subnational": ("puremacro.build_panel", "build_all_subnational"),
    "build_coverage_report": ("puremacro.build_panel", "build_coverage_report"),
    "build_sample_recipes": ("puremacro.build_panel", "build_sample_recipes"),
    "build_variable_coverage": ("puremacro.build_panel", "build_variable_coverage"),
    "compute_garch_sigma": ("puremacro.build_panel", "compute_garch_sigma"),
    "load_country": ("puremacro.build_panel", "load_country"),
    "merge_frames": ("puremacro.build_panel", "merge_frames"),
    "sa_audit": ("puremacro.build_panel", "sa_audit"),
    # Subnational panels
    "attach_structural_covariates": (
        "puremacro.build_subnational_panel",
        "attach_structural_covariates",
    ),
    "build_county_quarterly_panel": (
        "puremacro.build_subnational_panel",
        "build_county_quarterly_panel",
    ),
    "build_state_monthly_panel": (
        "puremacro.build_subnational_panel",
        "build_state_monthly_panel",
    ),
    # Domain thematic panels
    "build_climate_panel": ("puremacro.climate_panel", "build_climate_panel"),
    "build_financial_panel": ("puremacro.financial_panel", "build_financial_panel"),
}


def _forward_subnational_builders(name: str) -> Any:
    if name in ("build_mexico_state_panel", "build_eurostat_nuts2_panel"):
        sub = importlib.import_module("puremacro.build_subnational_panel")
        if hasattr(sub, name):
            val = getattr(sub, name)
            globals()[name] = val
            return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = list(_LAZY_EXPORTS)

__getattr__, __dir__ = bind_lazy_exports(
    __name__,
    globals(),
    _LAZY_EXPORTS,
    extra_getattr=_forward_subnational_builders,
)
