"""Quantitative Sovereign Default, Endogenous Maturity & Sudden-Stop Suite.

Implements:
1. Arellano (2008) & Chatterjee-Eyigungor (2012) endogenous default with
   short-term and long-term maturing coupon bonds, extreme-value taste shocks,
   and PCHIP bond-price schedule derivatives dq/db'.
2. A fiscal block on the short-term solver: fixed tax share, government
   spending in utility, and the implied spending, primary-balance and
   debt-to-output policies (``solve_fiscal_sovereign_default``), with fiscal
   rules (hard/soft debt ceilings, deficit limits and recession escape
   clauses, ``FiscalRule``).
3. Mendoza (2010) sudden-stop collateral constraints with Fisherian debt-deflation
   fire-sale amplification and precautionary deleveraging.
4. Sovereign spread term-structure decomposition and debt restructuring
   counterfactuals (haircuts and maturity extensions).
5. Stochastic (reduced-form) and structural (solved fiscal model) debt
   sustainability analysis (DSA) simulations.
"""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from puremacro._lazy_init import bind_lazy_exports

if TYPE_CHECKING:
    from ._results import (
        FiscalSovereignResult,
        RestructuringResult,
        SovereignDefaultResult,
        StochasticDSAResult,
        SuddenStopResult,
    )
    from .adaptation import (
        AdaptationDistribution,
        SovereignAdaptationParameters,
        SovereignAdaptationResult,
        audit_adaptation_distribution,
        audit_sovereign_adaptation,
        solve_sovereign_adaptation,
    )
    from .arellano import solve_sovereign_default, solve_sovereign_long_term
    from .banking import (
        SovereignBankingEquilibrium,
        SovereignBankingParameters,
        SovereignBankingResult,
        audit_sovereign_banking,
        solve_sovereign_banking,
        sovereign_bank_accounts,
    )
    from .dsa import (
        FiscalReactionEstimateResult,
        FiscalReactionFunction,
        compare_fiscal_rules_dsa,
        estimate_fiscal_reaction_function,
        fit_stochastic_dsa_from_data,
        simulate_fiscal_dsa,
        simulate_stochastic_dsa,
    )
    from .fiscal import solve_fiscal_sovereign_default
    from .measurement import ergodic_moments, value_of_market_access
    from .mendoza import compute_pigouvian_debt_tax, solve_sudden_stop
    from .restructuring import (
        decompose_spread_term_structure,
        evaluate_debt_restructuring,
    )
    from .rules import FiscalRule
    from .smm import SovereignSMMResult, calibrate_fiscal_sovereign_smm

__all__ = [
    "SovereignAdaptationParameters",
    "SovereignAdaptationResult",
    "AdaptationDistribution",
    "solve_sovereign_adaptation",
    "audit_sovereign_adaptation",
    "audit_adaptation_distribution",
    "SovereignBankingParameters",
    "SovereignBankingEquilibrium",
    "SovereignBankingResult",
    "sovereign_bank_accounts",
    "solve_sovereign_banking",
    "audit_sovereign_banking",
    "SovereignDefaultResult",
    "FiscalSovereignResult",
    "FiscalRule",
    "SuddenStopResult",
    "RestructuringResult",
    "StochasticDSAResult",
    "solve_sovereign_default",
    "solve_sovereign_long_term",
    "solve_fiscal_sovereign_default",
    "solve_sudden_stop",
    "compute_pigouvian_debt_tax",
    "decompose_spread_term_structure",
    "evaluate_debt_restructuring",
    "ergodic_moments",
    "value_of_market_access",
    "simulate_stochastic_dsa",
    "simulate_fiscal_dsa",
    "compare_fiscal_rules_dsa",
    "FiscalReactionFunction",
    "FiscalReactionEstimateResult",
    "estimate_fiscal_reaction_function",
    "fit_stochastic_dsa_from_data",
    "SovereignSMMResult",
    "calibrate_fiscal_sovereign_smm",
]

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    "FiscalSovereignResult": ("._results", "FiscalSovereignResult"),
    "RestructuringResult": ("._results", "RestructuringResult"),
    "SovereignDefaultResult": ("._results", "SovereignDefaultResult"),
    "StochasticDSAResult": ("._results", "StochasticDSAResult"),
    "SuddenStopResult": ("._results", "SuddenStopResult"),
    "solve_sovereign_default": (".arellano", "solve_sovereign_default"),
    "solve_sovereign_long_term": (".arellano", "solve_sovereign_long_term"),
    "SovereignAdaptationParameters": (".adaptation", "SovereignAdaptationParameters"),
    "SovereignAdaptationResult": (".adaptation", "SovereignAdaptationResult"),
    "AdaptationDistribution": (".adaptation", "AdaptationDistribution"),
    "solve_sovereign_adaptation": (".adaptation", "solve_sovereign_adaptation"),
    "audit_sovereign_adaptation": (".adaptation", "audit_sovereign_adaptation"),
    "audit_adaptation_distribution": (".adaptation", "audit_adaptation_distribution"),
    "SovereignBankingParameters": (".banking", "SovereignBankingParameters"),
    "SovereignBankingEquilibrium": (".banking", "SovereignBankingEquilibrium"),
    "SovereignBankingResult": (".banking", "SovereignBankingResult"),
    "sovereign_bank_accounts": (".banking", "sovereign_bank_accounts"),
    "solve_sovereign_banking": (".banking", "solve_sovereign_banking"),
    "audit_sovereign_banking": (".banking", "audit_sovereign_banking"),
    "FiscalReactionEstimateResult": (".dsa", "FiscalReactionEstimateResult"),
    "FiscalReactionFunction": (".dsa", "FiscalReactionFunction"),
    "compare_fiscal_rules_dsa": (".dsa", "compare_fiscal_rules_dsa"),
    "estimate_fiscal_reaction_function": (".dsa", "estimate_fiscal_reaction_function"),
    "fit_stochastic_dsa_from_data": (".dsa", "fit_stochastic_dsa_from_data"),
    "simulate_fiscal_dsa": (".dsa", "simulate_fiscal_dsa"),
    "simulate_stochastic_dsa": (".dsa", "simulate_stochastic_dsa"),
    "solve_fiscal_sovereign_default": (".fiscal", "solve_fiscal_sovereign_default"),
    "ergodic_moments": (".measurement", "ergodic_moments"),
    "value_of_market_access": (".measurement", "value_of_market_access"),
    "solve_sudden_stop": (".mendoza", "solve_sudden_stop"),
    "compute_pigouvian_debt_tax": (".mendoza", "compute_pigouvian_debt_tax"),
    "decompose_spread_term_structure": (".restructuring", "decompose_spread_term_structure"),
    "evaluate_debt_restructuring": (".restructuring", "evaluate_debt_restructuring"),
    "FiscalRule": (".rules", "FiscalRule"),
    "SovereignSMMResult": (".smm", "SovereignSMMResult"),
    "calibrate_fiscal_sovereign_smm": (".smm", "calibrate_fiscal_sovereign_smm"),
}

_COMPAT_SUBMODULES = frozenset({
    "_results",
    "_monotone",
    "_fiscal_paths",
    "arellano",
    "adaptation",
    "banking",
    "dsa",
    "rules",
    "fiscal",
    "measurement",
    "mendoza",
    "restructuring",
    "smm",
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
