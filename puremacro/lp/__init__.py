"""Local projections for puremacro: single-country, panel, IV, state-dep,
smooth, asymmetric, mean-group, CCE, GARCH-state, GARCH-in-mean,
quantile (ABG), lag-augmented (Montiel Olea & Plagborg-Møller 2021), and
LP-DiD (DGJT 2023)."""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from puremacro._lazy_init import bind_lazy_exports

if TYPE_CHECKING:
    from ._results import LPResult
    from .asymmetric import lp_asymmetric
    from .bayesian import BayesianLPResult, bayesian_lp
    from .cce import cce_panel_lp
    from .counterfactual import (
        OptimalPolicyPerturbationResult,
        PolicyCounterfactualResult,
        barnichon_mesters_opp,
        mckay_wolf_counterfactual,
    )
    from .distributional import (
        DistributionalBridgeResult,
        DistributionalLPResult,
        bridge_hank_distributional_irf,
        estimate_distributional_lp,
        estimate_quantile_lp,
    )
    from .garch_in_mean import lp_garch_in_mean
    from .garch_state import lp_garch_state
    from .iv import lp_iv, mop_critical_values, patnaik_effective_df
    from .iv_lewbel import lp_iv_lewbel
    from .jorda import lp_hac
    from .la_lp import la_lp, la_lp_iv
    from .lp_did import LPDiDResult, lp_did
    from .mean_group import mean_group_panel_lp
    from .panel import panel_lp
    from .panel_dk import panel_lp_dk
    from .panel_iv import panel_lp_iv
    from .panel_state_dep import (
        StateDepPanelLPResult,
        panel_lp_state_dep,
        panel_lp_state_dep_iv,
    )
    from .quantile import lp_quantile
    from .sensitivity import lp_sensitivity_grid
    from .smooth import SmoothLPResult, lp_smooth, smooth_lp
    from .state_dep import lp_state_dep, lp_state_dep_iv

__all__ = [
    "lp_hac", "LPResult", "panel_lp", "panel_lp_dk", "lp_iv", "lp_iv_lewbel", "panel_lp_iv",
    "mop_critical_values", "patnaik_effective_df",
    "StateDepPanelLPResult", "panel_lp_state_dep", "panel_lp_state_dep_iv",
    "lp_state_dep", "lp_state_dep_iv", "smooth_lp", "lp_smooth", "SmoothLPResult", "lp_asymmetric",
    "mean_group_panel_lp", "cce_panel_lp",
    "lp_garch_state", "lp_garch_in_mean",
    "lp_quantile", "la_lp", "la_lp_iv",
    "lp_did", "LPDiDResult",
    "DistributionalBridgeResult",
    "DistributionalLPResult",
    "bridge_hank_distributional_irf",
    "estimate_distributional_lp",
    "estimate_quantile_lp",
    "PolicyCounterfactualResult",
    "OptimalPolicyPerturbationResult",
    "mckay_wolf_counterfactual",
    "barnichon_mesters_opp",
    "lp_sensitivity_grid",
    "BayesianLPResult",
    "bayesian_lp",
]

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    "lp_hac": (".jorda", "lp_hac"),
    "LPResult": ("._results", "LPResult"),
    "panel_lp": (".panel", "panel_lp"),
    "panel_lp_dk": (".panel_dk", "panel_lp_dk"),
    "lp_did": (".lp_did", "lp_did"),
    "LPDiDResult": (".lp_did", "LPDiDResult"),
    "lp_iv": (".iv", "lp_iv"),
    "mop_critical_values": (".iv", "mop_critical_values"),
    "patnaik_effective_df": (".iv", "patnaik_effective_df"),
    "lp_iv_lewbel": (".iv_lewbel", "lp_iv_lewbel"),
    "panel_lp_iv": (".panel_iv", "panel_lp_iv"),
    "StateDepPanelLPResult": (".panel_state_dep", "StateDepPanelLPResult"),
    "panel_lp_state_dep": (".panel_state_dep", "panel_lp_state_dep"),
    "panel_lp_state_dep_iv": (".panel_state_dep", "panel_lp_state_dep_iv"),
    "lp_state_dep": (".state_dep", "lp_state_dep"),
    "lp_state_dep_iv": (".state_dep", "lp_state_dep_iv"),
    "smooth_lp": (".smooth", "smooth_lp"),
    "lp_smooth": (".smooth", "lp_smooth"),
    "SmoothLPResult": (".smooth", "SmoothLPResult"),
    "lp_asymmetric": (".asymmetric", "lp_asymmetric"),
    "mean_group_panel_lp": (".mean_group", "mean_group_panel_lp"),
    "cce_panel_lp": (".cce", "cce_panel_lp"),
    "lp_garch_state": (".garch_state", "lp_garch_state"),
    "lp_garch_in_mean": (".garch_in_mean", "lp_garch_in_mean"),
    "lp_quantile": (".quantile", "lp_quantile"),
    "la_lp": (".la_lp", "la_lp"),
    "la_lp_iv": (".la_lp", "la_lp_iv"),
    "DistributionalBridgeResult": (".distributional", "DistributionalBridgeResult"),
    "DistributionalLPResult": (".distributional", "DistributionalLPResult"),
    "bridge_hank_distributional_irf": (".distributional", "bridge_hank_distributional_irf"),
    "estimate_distributional_lp": (".distributional", "estimate_distributional_lp"),
    "estimate_quantile_lp": (".distributional", "estimate_quantile_lp"),
    "OptimalPolicyPerturbationResult": (".counterfactual", "OptimalPolicyPerturbationResult"),
    "PolicyCounterfactualResult": (".counterfactual", "PolicyCounterfactualResult"),
    "barnichon_mesters_opp": (".counterfactual", "barnichon_mesters_opp"),
    "mckay_wolf_counterfactual": (".counterfactual", "mckay_wolf_counterfactual"),
    "lp_sensitivity_grid": (".sensitivity", "lp_sensitivity_grid"),
    "BayesianLPResult": (".bayesian", "BayesianLPResult"),
    "bayesian_lp": (".bayesian", "bayesian_lp"),
}

_COMPAT_SUBMODULES = frozenset({
    "_common",
    "_results",
    "_panel_helpers",
    "jorda",
    "panel",
    "panel_dk",
    "iv",
    "iv_lewbel",
    "panel_iv",
    "panel_state_dep",
    "state_dep",
    "smooth",
    "asymmetric",
    "mean_group",
    "cce",
    "garch_state",
    "garch_in_mean",
    "quantile",
    "distributional",
    "counterfactual",
    "sensitivity",
    "bayesian",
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
