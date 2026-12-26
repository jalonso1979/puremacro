"""Structural models for puremacro.

Currently:
  - dmp_regime_dependent: DMP search-and-matching with a regime-dependent
    vacancy-cost multiplier (precautionary) and a regime-dependent
    discount factor (reaction-function expectation).
  - hank_sequence_space: Sequence-space heterogeneous-agent New Keynesian model
    (Auclert et al. 2021).
  - monetary_transmission: Comparative HANK vs RANK monetary and macroprudential
    transmission simulator (Kaplan, Moll & Violante 2018).
  - trade_policy: Multi-country multi-sector general equilibrium trade policy
    simulator (Caliendo & Parro 2015 exact hat algebra).
"""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from puremacro._lazy_init import bind_lazy_exports

if TYPE_CHECKING:
    from ._hank_schur import audit_hank_subspace_determinacy
    from .dmp_regime_dependent import (
        DMPParameters,
        DMPState,
        dmp_irf,
        dmp_steady_state,
    )
    from .hank_adjoint import HANKConsumptionGradientResult, hank_consumption_gradient
    from .hank_capital import (
        CapitalHANKSteadyState,
        calibrate_capital_hank,
        capital_production_block,
    )
    from .hank_equilibrium import HANKEquilibriumWorkspace, solve_hank_equilibrium
    from .hank_moments import hank_consumption_moments
    from .hank_nonlinear_continuation import (
        HANKContinuationAccuracyError,
        HANKNonlinearCorrection,
        HANKNonlinearSimulation,
        correct_hank_stochastic_state,
        simulate_hank_nonlinear,
        solve_hank_nonlinear_continuation,
    )
    from .hank_recursive import (
        HANKDistributionBasis,
        HANKStochasticResult,
        HANKStochasticTreeResult,
        StochasticHANKPolicy,
        solve_hank_stochastic_policy,
        solve_hank_stochastic_tree,
    )
    from .hank_reduction import (
        HANKMarginalBasis,
        ReducedStochasticHANKPolicy,
        solve_hank_reduced_kernel,
        solve_hank_reduced_policy,
    )
    from .hank_scenario_tree import (
        HANKScenarioTreeResult,
        monetary_scenario_tree,
        solve_hank_scenario_tree,
    )
    from .hank_second_order import (
        HANKSecondOrderAudit,
        SecondOrderHANKPolicy,
        solve_hank_second_order,
    )
    from .hank_sequence_space import (
        FakeNewsResult,
        FiscalTransferResult,
        NonlinearHANKResult,
        SequenceSpaceHANKResult,
        TwoAssetSequenceSpaceHANKResult,
        fake_news_algorithm,
        simulate_targeted_transfer,
        solve_hank_sequence_space,
        solve_nonlinear_transition,
        solve_two_asset_hank_sequence_space,
    )
    from .hank_two_asset_equilibrium import (
        TwoAssetHANKSteadyState,
        calibrate_two_asset_equilibrium,
    )
    from .information_nk import (
        InformationNKParameters,
        InformationNKPath,
        InformationNKSolution,
        audit_information_nk,
        solve_information_nk,
    )
    from .monetary_transmission import (
        MonetaryTransmissionResult,
        MonetaryTransmissionSimulator,
    )
    from .one_asset_hank import (
        OneAssetHANKResult,
        OneAssetHANKSteadyState,
        calibrate_one_asset_hank,
        solve_one_asset_hank,
    )
    from .trade_policy import (
        TradePolicySimulationResult,
        TradePolicySimulator,
    )

__all__ = [
    "DMPParameters",
    "DMPState",
    "dmp_steady_state",
    "dmp_irf",
    "SequenceSpaceHANKResult",
    "TwoAssetSequenceSpaceHANKResult",
    "FakeNewsResult",
    "FiscalTransferResult",
    "NonlinearHANKResult",
    "OneAssetHANKResult",
    "OneAssetHANKSteadyState",
    "calibrate_one_asset_hank",
    "solve_one_asset_hank",
    "HANKConsumptionGradientResult",
    "hank_consumption_gradient",
    "hank_consumption_moments",
    "solve_hank_sequence_space",
    "solve_two_asset_hank_sequence_space",
    "fake_news_algorithm",
    "simulate_targeted_transfer",
    "solve_nonlinear_transition",
    "MonetaryTransmissionSimulator",
    "MonetaryTransmissionResult",
    "TradePolicySimulator",
    "TradePolicySimulationResult",
    "HANKScenarioTreeResult",
    "monetary_scenario_tree",
    "solve_hank_scenario_tree",
    "HANKEquilibriumWorkspace",
    "solve_hank_equilibrium",
    "HANKDistributionBasis",
    "HANKStochasticResult",
    "HANKStochasticTreeResult",
    "StochasticHANKPolicy",
    "solve_hank_stochastic_policy",
    "solve_hank_stochastic_tree",
    "TwoAssetHANKSteadyState",
    "calibrate_two_asset_equilibrium",
    "HANKMarginalBasis",
    "ReducedStochasticHANKPolicy",
    "solve_hank_reduced_policy",
    "solve_hank_reduced_kernel",
    "HANKSecondOrderAudit",
    "SecondOrderHANKPolicy",
    "solve_hank_second_order",
    "CapitalHANKSteadyState",
    "calibrate_capital_hank",
    "capital_production_block",
    "HANKNonlinearCorrection",
    "HANKNonlinearSimulation",
    "HANKContinuationAccuracyError",
    "solve_hank_nonlinear_continuation",
    "correct_hank_stochastic_state",
    "simulate_hank_nonlinear",
    "InformationNKParameters",
    "InformationNKSolution",
    "InformationNKPath",
    "solve_information_nk",
    "audit_information_nk",
    "audit_hank_subspace_determinacy",
]

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    "DMPParameters": (".dmp_regime_dependent", "DMPParameters"),
    "DMPState": (".dmp_regime_dependent", "DMPState"),
    "dmp_steady_state": (".dmp_regime_dependent", "dmp_steady_state"),
    "dmp_irf": (".dmp_regime_dependent", "dmp_irf"),
    "SequenceSpaceHANKResult": (".hank_sequence_space", "SequenceSpaceHANKResult"),
    "TwoAssetSequenceSpaceHANKResult": (".hank_sequence_space", "TwoAssetSequenceSpaceHANKResult"),
    "FakeNewsResult": (".hank_sequence_space", "FakeNewsResult"),
    "FiscalTransferResult": (".hank_sequence_space", "FiscalTransferResult"),
    "NonlinearHANKResult": (".hank_sequence_space", "NonlinearHANKResult"),
    "solve_hank_sequence_space": (".hank_sequence_space", "solve_hank_sequence_space"),
    "solve_two_asset_hank_sequence_space": (".hank_sequence_space", "solve_two_asset_hank_sequence_space"),
    "fake_news_algorithm": (".hank_sequence_space", "fake_news_algorithm"),
    "simulate_targeted_transfer": (".hank_sequence_space", "simulate_targeted_transfer"),
    "solve_nonlinear_transition": (".hank_sequence_space", "solve_nonlinear_transition"),
    "MonetaryTransmissionSimulator": (".monetary_transmission", "MonetaryTransmissionSimulator"),
    "MonetaryTransmissionResult": (".monetary_transmission", "MonetaryTransmissionResult"),
    "OneAssetHANKResult": (".one_asset_hank", "OneAssetHANKResult"),
    "OneAssetHANKSteadyState": (".one_asset_hank", "OneAssetHANKSteadyState"),
    "calibrate_one_asset_hank": (".one_asset_hank", "calibrate_one_asset_hank"),
    "solve_one_asset_hank": (".one_asset_hank", "solve_one_asset_hank"),
    "TradePolicySimulator": (".trade_policy", "TradePolicySimulator"),
    "TradePolicySimulationResult": (".trade_policy", "TradePolicySimulationResult"),
    "HANKScenarioTreeResult": (".hank_scenario_tree", "HANKScenarioTreeResult"),
    "monetary_scenario_tree": (".hank_scenario_tree", "monetary_scenario_tree"),
    "solve_hank_scenario_tree": (".hank_scenario_tree", "solve_hank_scenario_tree"),
    "HANKConsumptionGradientResult": (".hank_adjoint", "HANKConsumptionGradientResult"),
    "hank_consumption_gradient": (".hank_adjoint", "hank_consumption_gradient"),
    "hank_consumption_moments": (".hank_moments", "hank_consumption_moments"),
    "HANKEquilibriumWorkspace": (".hank_equilibrium", "HANKEquilibriumWorkspace"),
    "solve_hank_equilibrium": (".hank_equilibrium", "solve_hank_equilibrium"),
    "HANKDistributionBasis": (".hank_recursive", "HANKDistributionBasis"),
    "HANKStochasticResult": (".hank_recursive", "HANKStochasticResult"),
    "HANKStochasticTreeResult": (".hank_recursive", "HANKStochasticTreeResult"),
    "StochasticHANKPolicy": (".hank_recursive", "StochasticHANKPolicy"),
    "solve_hank_stochastic_policy": (".hank_recursive", "solve_hank_stochastic_policy"),
    "solve_hank_stochastic_tree": (".hank_recursive", "solve_hank_stochastic_tree"),
    "TwoAssetHANKSteadyState": (".hank_two_asset_equilibrium", "TwoAssetHANKSteadyState"),
    "calibrate_two_asset_equilibrium": (".hank_two_asset_equilibrium", "calibrate_two_asset_equilibrium"),
    "HANKMarginalBasis": (".hank_reduction", "HANKMarginalBasis"),
    "ReducedStochasticHANKPolicy": (".hank_reduction", "ReducedStochasticHANKPolicy"),
    "solve_hank_reduced_policy": (".hank_reduction", "solve_hank_reduced_policy"),
    "solve_hank_reduced_kernel": (".hank_reduction", "solve_hank_reduced_kernel"),
    "HANKSecondOrderAudit": (".hank_second_order", "HANKSecondOrderAudit"),
    "SecondOrderHANKPolicy": (".hank_second_order", "SecondOrderHANKPolicy"),
    "solve_hank_second_order": (".hank_second_order", "solve_hank_second_order"),
    "CapitalHANKSteadyState": (".hank_capital", "CapitalHANKSteadyState"),
    "calibrate_capital_hank": (".hank_capital", "calibrate_capital_hank"),
    "capital_production_block": (".hank_capital", "capital_production_block"),
    "HANKNonlinearCorrection": (".hank_nonlinear_continuation", "HANKNonlinearCorrection"),
    "HANKNonlinearSimulation": (".hank_nonlinear_continuation", "HANKNonlinearSimulation"),
    "HANKContinuationAccuracyError": (".hank_nonlinear_continuation", "HANKContinuationAccuracyError"),
    "solve_hank_nonlinear_continuation": (".hank_nonlinear_continuation", "solve_hank_nonlinear_continuation"),
    "correct_hank_stochastic_state": (".hank_nonlinear_continuation", "correct_hank_stochastic_state"),
    "simulate_hank_nonlinear": (".hank_nonlinear_continuation", "simulate_hank_nonlinear"),
    "InformationNKParameters": (".information_nk", "InformationNKParameters"),
    "InformationNKSolution": (".information_nk", "InformationNKSolution"),
    "InformationNKPath": (".information_nk", "InformationNKPath"),
    "solve_information_nk": (".information_nk", "solve_information_nk"),
    "audit_information_nk": (".information_nk", "audit_information_nk"),
    "audit_hank_subspace_determinacy": ("._hank_schur", "audit_hank_subspace_determinacy"),
}

_COMPAT_SUBMODULES = frozenset({
    "dmp_regime_dependent",
    "hank_sequence_space",
    "monetary_transmission",
    "one_asset_hank",
    "hank_scenario_tree",
    "hank_moments",
    "hank_adjoint",
    "_hank_tangent",
    "hank_equilibrium",
    "_hank_one_asset_recursive",
    "hank_recursive",
    "hank_two_asset_equilibrium",
    "_hank_schur",
    "hank_reduction",
    "_hank_second_order",
    "hank_second_order",
    "hank_capital",
    "_hank_stochastic_tree",
    "hank_nonlinear_continuation",
    "information_nk",
    "trade_policy",
})


_TABULAR_ATTACH_CLASSES = frozenset({
    "OneAssetHANKResult",
    "OneAssetHANKSteadyState",
    "HANKStochasticResult",
    "HANKStochasticTreeResult",
    "HANKScenarioTreeResult",
})


def _post_resolve(name: str, val: Any, mod: Any) -> Any:
    if name in _TABULAR_ATTACH_CLASSES and isinstance(val, type):
        from puremacro.core.results import attach_tabular_methods

        attach_tabular_methods(val)
    return val


def _extra_getattr(name: str) -> Any:
    if name in _COMPAT_SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        if name in ("one_asset_hank", "hank_recursive", "hank_scenario_tree"):
            from puremacro.core.results import attach_tabular_methods

            for cls_name in _TABULAR_ATTACH_CLASSES:
                cls_obj = getattr(mod, cls_name, None)
                if isinstance(cls_obj, type):
                    attach_tabular_methods(cls_obj)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__getattr__, __dir__ = bind_lazy_exports(
    __name__,
    globals(),
    _LAZY_EXPORTS,
    extra_getattr=_extra_getattr,
    post_resolve=_post_resolve,
)
