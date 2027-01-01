"""puremacro.dp -- declarative front end for dynamic programs.

Declare states, shocks, choices, a reward, constraints and (optionally) an
equilibrium condition as symbolic equations. ``Model.solve`` dispatches to
the corresponding solver. Equations use Dynare expression syntax and are
parsed by the ``.mod`` parser, so the model stays symbolic.

Targets: discrete VFI (infinite and finite horizon), the endogenous grid
method with an optional discrete choice and taste shocks (``method="egm"``),
the continuous-time HJB upwind scheme for models declared with ``drift``
(``method="hjb"``), and scalar-price stationary general equilibrium for each.
Use ``load_ha`` for Aiyagari and Huggett transitions. With ``load_economy``,
specify your own named market equations and policy experiments.
Use ``Model.categorical`` for action-dependent probabilities and optionally
``Model.continuous`` for a bounded scalar decision. ``differentiate_mod``
reports local sensitivities of supported stationary problems. For pension
reforms with endogenous retirement, see ``load_olg`` and ``solve_olg``.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from puremacro._lazy_init import bind_lazy_exports

if TYPE_CHECKING:
    from puremacro.dp._expr import ModelSpecError, crra
    from puremacro.dp._ha_spec import load_risk_ha
    from puremacro.dp._panel import Panel
    from puremacro.dp._results import DPSolution
    from puremacro.dp.economy import (
        Economy,
        EconomyCalibration,
        EconomySteadyState,
        EconomyTransition,
        load_economy,
        solve_economy,
    )
    from puremacro.dp.economy_jacobian import EconomyJacobian, economy_jacobian
    from puremacro.dp.equilibria import (
        EquilibriumSet,
        StationaryEquilibrium,
        enumerate_equilibria,
    )
    from puremacro.dp.estimation import DPEstimate, DPSimulation, estimate_mod
    from puremacro.dp.ha import HAModel, HASteadyState, HATransition, load_ha, solve_ha
    from puremacro.dp.ha_estimation import HAEstimate, estimate_ha, ha_moments
    from puremacro.dp.ha_risk import RiskEconomy, RiskEquilibrium
    from puremacro.dp.lifecycle import LifeCycleModel, LifeCycleSolution, load_lifecycle
    from puremacro.dp.lifecycle_fiscal import (
        PensionBalance,
        balance_pension,
        pension_accounts,
    )
    from puremacro.dp.model import Model
    from puremacro.dp.modfile import explain_mod, load_mod, solve_mod
    from puremacro.dp.olg import OLGModel, OLGSteadyState, OLGTransition, load_olg, solve_olg
    from puremacro.dp.pension_ge import (
        PensionEconomy,
        PensionEquilibrium,
        PensionReform,
        load_pension_ge,
    )
    from puremacro.dp.pension_refinement import PensionRefinement
    from puremacro.dp.pension_transition import PensionTransition, pension_transition
    from puremacro.dp.portfolio import PortfolioRefinement, audit_portfolio, refine_portfolio
    from puremacro.dp.processes import AR1, Jump, Markov
    from puremacro.dp.refinement import refine_decision
    from puremacro.dp.robustness import RobustnessStudy
    from puremacro.dp.sensitivity import DPSensitivity, differentiate_mod
    from puremacro.dp.two_asset_economy import (
        TwoAssetEconomy,
        TwoAssetEquilibrium,
        load_two_asset_economy,
    )
    from puremacro.dp.two_asset_transition import TwoAssetJacobian, TwoAssetTransition

__all__ = [
    "AR1", "DPSolution", "Jump", "Markov", "Model", "ModelSpecError", "Panel", "crra",
    "LifeCycleModel", "LifeCycleSolution", "load_lifecycle",
    "PensionBalance", "balance_pension", "pension_accounts",
    "RiskEconomy", "RiskEquilibrium", "load_risk_ha",
    "PensionRefinement", "PensionTransition", "pension_transition", "HAEstimate", "estimate_ha", "ha_moments",
    "PensionEconomy", "PensionEquilibrium", "PensionReform", "load_pension_ge",
    "OLGModel", "OLGSteadyState", "OLGTransition", "load_olg", "solve_olg",
    "DPSensitivity", "differentiate_mod",
    "DPEstimate", "DPSimulation", "estimate_mod",
    "PortfolioRefinement", "audit_portfolio", "refine_portfolio",
    "TwoAssetEconomy", "TwoAssetEquilibrium", "load_two_asset_economy",
    "TwoAssetJacobian", "TwoAssetTransition",
    "EconomyJacobian", "economy_jacobian", "EconomyCalibration",
    "RobustnessStudy", "Economy", "EconomySteadyState", "EconomyTransition", "load_economy", "solve_economy",
    "HAModel", "HASteadyState", "HATransition", "load_ha", "solve_ha",
    "EquilibriumSet", "StationaryEquilibrium", "enumerate_equilibria", "refine_decision", "explain_mod", "load_mod", "solve_mod",
]

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    "ModelSpecError": ("._expr", "ModelSpecError"),
    "crra": ("._expr", "crra"),
    "Panel": ("._panel", "Panel"),
    "DPSolution": ("._results", "DPSolution"),
    "Model": (".model", "Model"),
    "EquilibriumSet": (".equilibria", "EquilibriumSet"),
    "StationaryEquilibrium": (".equilibria", "StationaryEquilibrium"),
    "enumerate_equilibria": (".equilibria", "enumerate_equilibria"),
    "AR1": (".processes", "AR1"),
    "Jump": (".processes", "Jump"),
    "Markov": (".processes", "Markov"),
    "explain_mod": (".modfile", "explain_mod"),
    "load_mod": (".modfile", "load_mod"),
    "solve_mod": (".modfile", "solve_mod"),
    "refine_decision": (".refinement", "refine_decision"),
    "LifeCycleModel": (".lifecycle", "LifeCycleModel"),
    "LifeCycleSolution": (".lifecycle", "LifeCycleSolution"),
    "load_lifecycle": (".lifecycle", "load_lifecycle"),
    "PensionBalance": (".lifecycle_fiscal", "PensionBalance"),
    "balance_pension": (".lifecycle_fiscal", "balance_pension"),
    "pension_accounts": (".lifecycle_fiscal", "pension_accounts"),
    "PensionRefinement": (".pension_refinement", "PensionRefinement"),
    "PensionTransition": (".pension_transition", "PensionTransition"),
    "pension_transition": (".pension_transition", "pension_transition"),
    "RiskEconomy": (".ha_risk", "RiskEconomy"),
    "RiskEquilibrium": (".ha_risk", "RiskEquilibrium"),
    "load_risk_ha": ("._ha_spec", "load_risk_ha"),
    "HAEstimate": (".ha_estimation", "HAEstimate"),
    "estimate_ha": (".ha_estimation", "estimate_ha"),
    "ha_moments": (".ha_estimation", "ha_moments"),
    "PensionEconomy": (".pension_ge", "PensionEconomy"),
    "PensionEquilibrium": (".pension_ge", "PensionEquilibrium"),
    "PensionReform": (".pension_ge", "PensionReform"),
    "load_pension_ge": (".pension_ge", "load_pension_ge"),
    "OLGModel": (".olg", "OLGModel"),
    "OLGSteadyState": (".olg", "OLGSteadyState"),
    "OLGTransition": (".olg", "OLGTransition"),
    "load_olg": (".olg", "load_olg"),
    "solve_olg": (".olg", "solve_olg"),
    "DPSensitivity": (".sensitivity", "DPSensitivity"),
    "differentiate_mod": (".sensitivity", "differentiate_mod"),
    "DPEstimate": (".estimation", "DPEstimate"),
    "DPSimulation": (".estimation", "DPSimulation"),
    "estimate_mod": (".estimation", "estimate_mod"),
    "PortfolioRefinement": (".portfolio", "PortfolioRefinement"),
    "audit_portfolio": (".portfolio", "audit_portfolio"),
    "refine_portfolio": (".portfolio", "refine_portfolio"),
    "Economy": (".economy", "Economy"),
    "EconomyCalibration": ("._economy_calibration", "EconomyCalibration"),
    "EconomySteadyState": (".economy", "EconomySteadyState"),
    "EconomyTransition": (".economy", "EconomyTransition"),
    "load_economy": (".economy", "load_economy"),
    "solve_economy": (".economy", "solve_economy"),
    "TwoAssetEconomy": (".two_asset_economy", "TwoAssetEconomy"),
    "TwoAssetEquilibrium": (".two_asset_economy", "TwoAssetEquilibrium"),
    "load_two_asset_economy": (".two_asset_economy", "load_two_asset_economy"),
    "TwoAssetJacobian": (".two_asset_transition", "TwoAssetJacobian"),
    "TwoAssetTransition": (".two_asset_transition", "TwoAssetTransition"),
    "EconomyJacobian": (".economy_jacobian", "EconomyJacobian"),
    "economy_jacobian": (".economy_jacobian", "economy_jacobian"),
    "RobustnessStudy": (".robustness", "RobustnessStudy"),
    "HAModel": (".ha", "HAModel"),
    "HASteadyState": (".ha", "HASteadyState"),
    "HATransition": (".ha", "HATransition"),
    "load_ha": (".ha", "load_ha"),
    "solve_ha": (".ha", "solve_ha"),
}

__getattr__, __dir__ = bind_lazy_exports(__name__, globals(), _LAZY_EXPORTS)
