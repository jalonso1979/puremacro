"""Curated time-series, spectral, factor, MIDAS & realized-volatility estimators.

PEP 562 lazy domain namespace grouping standalone time-series modules while
keeping cold-import footprint strictly bounded (``<= 25`` ``puremacro.*`` modules,
zero ``matplotlib`` eager loads).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from puremacro._lazy_init import bind_lazy_exports

if TYPE_CHECKING:
    from puremacro import (
        cointegration_modern,
        cycles,
        factor,
        midas,
        realized_vol,
        spectral,
    )
    from puremacro.cointegration_modern import (
        DOLSResult,
        FMOLSResult,
        PhillipsOuliarisResult,
        dols,
        fm_ols,
        phillips_ouliaris,
    )
    from puremacro.cycles import (
        CycleResult,
        baxter_king_filter,
        beveridge_nelson_filter,
        christiano_fitzgerald_filter,
        hamilton_filter,
        hp_filter,
    )
    from puremacro.factor import bai_ng_ic, pca_factors, static_dfm_fit
    from puremacro.midas import (
        BetaMidasResult,
        GarchMidasResult,
        UMidasResult,
        beta_midas,
        garch_midas,
        u_midas,
    )
    from puremacro.realized_vol import (
        bipower_variation,
        daily_rv_panel,
        har_rv,
        realized_jump,
        realized_variance,
    )
    from puremacro.spectral import (
        WelchCrossResult,
        business_cycle_band_power,
        welch_cross,
        welch_psd,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    # Submodule namespaces
    "cointegration_modern": ("puremacro.cointegration_modern", None),
    "cycles": ("puremacro.cycles", None),
    "spectral": ("puremacro.spectral", None),
    "midas": ("puremacro.midas", None),
    "factor": ("puremacro.factor", None),
    "realized_vol": ("puremacro.realized_vol", None),
    # Cointegration estimators & result classes
    "fm_ols": ("puremacro.cointegration_modern", "fm_ols"),
    "dols": ("puremacro.cointegration_modern", "dols"),
    "phillips_ouliaris": ("puremacro.cointegration_modern", "phillips_ouliaris"),
    "FMOLSResult": ("puremacro.cointegration_modern", "FMOLSResult"),
    "DOLSResult": ("puremacro.cointegration_modern", "DOLSResult"),
    "PhillipsOuliarisResult": ("puremacro.cointegration_modern", "PhillipsOuliarisResult"),
    # Trend-cycle filters
    "CycleResult": ("puremacro.cycles", "CycleResult"),
    "hamilton_filter": ("puremacro.cycles", "hamilton_filter"),
    "baxter_king_filter": ("puremacro.cycles", "baxter_king_filter"),
    "christiano_fitzgerald_filter": ("puremacro.cycles", "christiano_fitzgerald_filter"),
    "beveridge_nelson_filter": ("puremacro.cycles", "beveridge_nelson_filter"),
    "hp_filter": ("puremacro.cycles", "hp_filter"),
    # Frequency-domain spectral analysis
    "welch_psd": ("puremacro.spectral", "welch_psd"),
    "welch_cross": ("puremacro.spectral", "welch_cross"),
    "business_cycle_band_power": ("puremacro.spectral", "business_cycle_band_power"),
    "WelchCrossResult": ("puremacro.spectral", "WelchCrossResult"),
    # Mixed-data sampling (MIDAS)
    "u_midas": ("puremacro.midas", "u_midas"),
    "beta_midas": ("puremacro.midas", "beta_midas"),
    "garch_midas": ("puremacro.midas", "garch_midas"),
    "UMidasResult": ("puremacro.midas", "UMidasResult"),
    "BetaMidasResult": ("puremacro.midas", "BetaMidasResult"),
    "GarchMidasResult": ("puremacro.midas", "GarchMidasResult"),
    # Factor models
    "pca_factors": ("puremacro.factor", "pca_factors"),
    "bai_ng_ic": ("puremacro.factor", "bai_ng_ic"),
    "static_dfm_fit": ("puremacro.factor", "static_dfm_fit"),
    # High-frequency realized volatility
    "realized_variance": ("puremacro.realized_vol", "realized_variance"),
    "bipower_variation": ("puremacro.realized_vol", "bipower_variation"),
    "realized_jump": ("puremacro.realized_vol", "realized_jump"),
    "daily_rv_panel": ("puremacro.realized_vol", "daily_rv_panel"),
    "har_rv": ("puremacro.realized_vol", "har_rv"),
}

__all__ = list(_LAZY_EXPORTS)

__getattr__, __dir__ = bind_lazy_exports(__name__, globals(), _LAZY_EXPORTS)
