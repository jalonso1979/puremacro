"""Reduced-form VAR + identification + IRF/FEVD/bootstrap.

The cross-country counterpart is :func:`gvar`, the Global VAR of Pesaran,
Schuermann and Weiner (2004): country VARX* models linked by trade weights
and solved into one global system, with generalised IRFs, a generalised
FEVD, persistence profiles and a weak-exogeneity test.
"""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from puremacro._lazy_init import bind_lazy_exports

if TYPE_CHECKING:
    from puremacro.lp.counterfactual import (
        OptimalPolicyPerturbationResult,
        PolicyCounterfactualResult,
        barnichon_mesters_opp,
        mckay_wolf_counterfactual,
    )

    from ._gvar_null_bootstrap import GVARIndependentNullResult
    from ._results import VarEstimateResult
    from .bootstrap import bootstrap_bands
    from .bvar import minnesota_gibbs, minnesota_posterior
    from .bvar_sv import BVAR_SVForecast, BVAR_SVResult, bvar_sv
    from .estimate import companion, estimate_var as fit_var, is_stable, lag_select
    from .favar import FAVARResult, favar
    from .functional import FunctionalVARResult, estimate_functional_var
    from .gvar import (
        CountryVARX,
        GVARGIRFResult,
        GVARResult,
        WeakExogeneityResult,
        gvar,
        solve_gvar,
        star_variables,
    )
    from .irf import fevd, gfevd, historical_decomp, irf
    from .peak import peak_distribution, peak_summary
    from .scenario import (
        ConditionalForecastResult,
        LinearPathCondition,
        conditional_forecast,
        structural_scenario,
        var_forecast,
    )
    from .svar import (
        SVARResult,
        svar_heteroskedastic,
        svar_non_gaussian,
        svar_proxy,
        svar_sign_narrative,
    )
    from .identify.narrative_sign import NarrativeRestriction
    from .identify.proxy_robust import ProxyARSetResult, proxy_svar_ar_set
    from .identify.unified import (
        ProxyRestriction,
        UnifiedSVARResult,
        unified_svar,
    )

__all__ = [
    "GVARIndependentNullResult",
    "fit_var", "lag_select", "companion", "is_stable",
    "irf", "fevd", "gfevd", "historical_decomp", "bootstrap_bands",
    "minnesota_posterior", "minnesota_gibbs",
    "bvar_sv", "BVAR_SVResult", "BVAR_SVForecast",
    "peak_summary", "peak_distribution",
    "favar", "FAVARResult",
    "gvar", "solve_gvar", "star_variables",
    "GVARResult", "CountryVARX", "GVARGIRFResult", "WeakExogeneityResult",
    "VarEstimateResult",
    "SVARResult",
    "svar_heteroskedastic",
    "svar_non_gaussian",
    "svar_proxy",
    "svar_sign_narrative",
    "NarrativeRestriction",
    "ProxyARSetResult",
    "proxy_svar_ar_set",
    "ProxyRestriction",
    "UnifiedSVARResult",
    "unified_svar",
    "FunctionalVARResult",
    "estimate_functional_var",
    "ConditionalForecastResult",
    "LinearPathCondition",
    "var_forecast",
    "conditional_forecast",
    "structural_scenario",
    "PolicyCounterfactualResult",
    "OptimalPolicyPerturbationResult",
    "mckay_wolf_counterfactual",
    "barnichon_mesters_opp",
]

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    "fit_var": (".estimate", "estimate_var"),
    "lag_select": (".estimate", "lag_select"),
    "companion": (".estimate", "companion"),
    "is_stable": (".estimate", "is_stable"),
    "irf": (".irf", "irf"),
    "fevd": (".irf", "fevd"),
    "gfevd": (".irf", "gfevd"),
    "historical_decomp": (".irf", "historical_decomp"),
    "bootstrap_bands": (".bootstrap", "bootstrap_bands"),
    "minnesota_posterior": (".bvar", "minnesota_posterior"),
    "minnesota_gibbs": (".bvar", "minnesota_gibbs"),
    "bvar_sv": (".bvar_sv", "bvar_sv"),
    "BVAR_SVResult": (".bvar_sv", "BVAR_SVResult"),
    "BVAR_SVForecast": (".bvar_sv", "BVAR_SVForecast"),
    "peak_summary": (".peak", "peak_summary"),
    "peak_distribution": (".peak", "peak_distribution"),
    "favar": (".favar", "favar"),
    "FAVARResult": (".favar", "FAVARResult"),
    "gvar": (".gvar", "gvar"),
    "solve_gvar": (".gvar", "solve_gvar"),
    "star_variables": (".gvar", "star_variables"),
    "GVARResult": (".gvar", "GVARResult"),
    "CountryVARX": (".gvar", "CountryVARX"),
    "GVARGIRFResult": (".gvar", "GVARGIRFResult"),
    "WeakExogeneityResult": (".gvar", "WeakExogeneityResult"),
    "VarEstimateResult": ("._results", "VarEstimateResult"),
    "GVARIndependentNullResult": ("._gvar_null_bootstrap", "GVARIndependentNullResult"),
    "SVARResult": (".svar", "SVARResult"),
    "svar_heteroskedastic": (".svar", "svar_heteroskedastic"),
    "svar_non_gaussian": (".svar", "svar_non_gaussian"),
    "svar_proxy": (".svar", "svar_proxy"),
    "svar_sign_narrative": (".svar", "svar_sign_narrative"),
    "NarrativeRestriction": (".identify.narrative_sign", "NarrativeRestriction"),
    "ProxyARSetResult": (".identify.proxy_robust", "ProxyARSetResult"),
    "proxy_svar_ar_set": (".identify.proxy_robust", "proxy_svar_ar_set"),
    "ProxyRestriction": (".identify.unified", "ProxyRestriction"),
    "UnifiedSVARResult": (".identify.unified", "UnifiedSVARResult"),
    "unified_svar": (".identify.unified", "unified_svar"),
    "FunctionalVARResult": (".functional", "FunctionalVARResult"),
    "estimate_functional_var": (".functional", "estimate_functional_var"),
    "ConditionalForecastResult": (".scenario", "ConditionalForecastResult"),
    "LinearPathCondition": (".scenario", "LinearPathCondition"),
    "conditional_forecast": (".scenario", "conditional_forecast"),
    "structural_scenario": (".scenario", "structural_scenario"),
    "var_forecast": (".scenario", "var_forecast"),
    # Severed cross-package eager import from puremacro.lp.counterfactual (Q3)
    "OptimalPolicyPerturbationResult": ("puremacro.lp.counterfactual", "OptimalPolicyPerturbationResult"),
    "PolicyCounterfactualResult": ("puremacro.lp.counterfactual", "PolicyCounterfactualResult"),
    "barnichon_mesters_opp": ("puremacro.lp.counterfactual", "barnichon_mesters_opp"),
    "mckay_wolf_counterfactual": ("puremacro.lp.counterfactual", "mckay_wolf_counterfactual"),
}

_COMPAT_SUBMODULES = frozenset({
    "estimate",
    "bootstrap",
    "bvar",
    "peak",
    "_results",
    "identify",
    "_gvar_null_bootstrap",
    "svar",
    "functional",
    "scenario",
})


def _extra_getattr(name: str) -> Any:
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
