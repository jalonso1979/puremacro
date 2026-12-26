"""Real-time (vintage) macro data across statistical agencies.

A *vintage* is one published edition of a series. Statistical offices
revise, so every reference period has a sequence of editions, and the
difference between the first and the last is the revision that
news-vs-noise tests are about.

Public surface
--------------
- :func:`vintage_panel`      — cross-country panel of editions
- :func:`alfred_vintages`    — every archived edition of one ALFRED series
- :class:`VintagePanel`      — the container, with the revision helpers
- :func:`vintage_catalog`    — which series backs which (country, variable)
- :data:`VINTAGE_SEMANTICS`  — what each provider's vintage date means

Read :data:`VINTAGE_SEMANTICS` before using a vintage date as an event
date: some providers stamp the national release, others the date the
archive ingested it.
"""
from __future__ import annotations

from typing import Any, Callable

from ._base import (
    VINTAGE_COLUMNS,
    VINTAGE_SEMANTICS,
    VintagePanel,
    available_providers,
    normalize_vintage_frame,
    provider_countries,
    register_provider,
)
from .catalog import (
    CANONICAL_VARIABLES,
    canonical_variable,
    providers_for,
    resolve_series,
    vintage_catalog,
)
from .alfred import alfred_vintages, parse_alfredgraph_csv


def _register_all() -> None:
    """Register every bundled provider.

    Import order matters only in that each module's ``_register`` adds
    its own catalogue entries; providers are otherwise independent.
    """
    from . import alfred as _alfred
    from . import banrep as _banrep
    from . import banxico as _banxico
    from . import banxico_expectations as _banxico_expectations
    from . import bcb as _bcb
    from . import bcb_focus as _bcb_focus
    from . import bcch as _bcch
    from . import bcra as _bcra
    from . import bcrp as _bcrp
    from . import bundesbank as _bundesbank
    from . import ecb_rtd as _ecb_rtd
    from . import inegi as _inegi
    from . import oecd_stes as _oecd_stes
    from . import ons as _ons
    from . import statcan as _statcan

    for mod in (
        _oecd_stes,
        _alfred,
        _bundesbank,
        _ons,
        _statcan,
        _ecb_rtd,
        _banxico,
        _inegi,
        _bcb,
        _bcch,
        _banrep,
        _bcrp,
        _bcra,
        _bcb_focus,
        _banxico_expectations,
    ):
        try:
            mod._register()
        except Exception as exc:                          # pragma: no cover
            import warnings
            warnings.warn(
                f"puremacro.fetch.realtime: provider {mod.__name__} failed to "
                f"register: {exc}", UserWarning, stacklevel=2,
            )


_register_all()

from .panel import DEFAULT_PROVIDER_ORDER, SUPPORTED_FREQUENCIES, vintage_panel
from .seasonal import (
    SEASONAL_F_MIN,
    SEASONAL_MIN_OBS,
    SEASONAL_RANGE_MIN,
    SEASONAL_WINDOW,
    drop_unadjusted_editions,
    seasonal_signature,
)
from .canary import (
    SchemaCanary,
    SchemaDriftError,
    SchemaDriftWarning,
    validate_payload as _base_validate_payload,
)
from .banrep import check_banrep_canary
from .banxico_expectations import check_banxico_expectations_canary
from .bcb_focus import check_bcb_focus_canary
from .bcra import check_bcra_canary
from .bcrp import check_bcrp_canary
from .cartridge import (
    load_realtime_cartridge,
    pack_realtime_cartridge,
)

_EXTENDED_CANARIES: dict[str, Callable[..., tuple[bool, str]]] = {
    "banrep": check_banrep_canary,
    "bcrp": check_bcrp_canary,
    "bcra": check_bcra_canary,
    "bcb_focus": check_bcb_focus_canary,
    "banxico_expectations": check_banxico_expectations_canary,
}


def validate_payload(
    provider: str,
    payload: Any,
    *,
    raise_on_drift: bool = False,
    on_drift: str | None = None,
) -> tuple[bool, str]:
    """Validate ``payload`` against ``provider``'s schema canary across all providers."""
    prov = str(provider).lower()
    ext = _EXTENDED_CANARIES.get(prov)
    if ext is not None:
        return ext(payload, raise_on_drift=raise_on_drift, on_drift=on_drift)
    return _base_validate_payload(
        provider, payload, raise_on_drift=raise_on_drift, on_drift=on_drift,
    )


__all__ = [
    # container + shape
    "VintagePanel", "VINTAGE_COLUMNS", "VINTAGE_SEMANTICS",
    "normalize_vintage_frame",
    # entry points
    "vintage_panel", "alfred_vintages", "parse_alfredgraph_csv",
    # catalog
    "vintage_catalog", "canonical_variable", "CANONICAL_VARIABLES",
    "resolve_series", "providers_for",
    # registry
    "available_providers", "provider_countries", "register_provider",
    "DEFAULT_PROVIDER_ORDER", "SUPPORTED_FREQUENCIES",
    # seasonality screen
    "seasonal_signature", "drop_unadjusted_editions",
    "SEASONAL_F_MIN", "SEASONAL_RANGE_MIN", "SEASONAL_MIN_OBS", "SEASONAL_WINDOW",
    # schema drift canaries
    "SchemaCanary", "SchemaDriftError", "SchemaDriftWarning", "validate_payload",
    # portable cartridges
    "pack_realtime_cartridge", "load_realtime_cartridge",
]
