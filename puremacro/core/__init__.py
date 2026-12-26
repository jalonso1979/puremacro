"""Core unified abstractions, protocols, result mixins, and adapters for PureMacro."""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from puremacro._lazy_init import bind_lazy_exports

if TYPE_CHECKING:
    from .continuation import (
        ContinuationAttempt,
        EquilibriumBranchResult,
        EquilibriumFold,
        continue_equilibrium,
    )
    from .equilibrium import (
        EquilibriumLinearization,
        EquilibriumSensitivityResult,
        EquilibriumSystem,
        linearize_equilibrium,
    )
    from .protocol import (
        DFMDifferentiableAdapter,
        DSGEDifferentiableAdapter,
        DifferentiableModel,
        DynamicModelDifferentiableAdapter,
        HANKDAGDifferentiableAdapter,
        SpatialDifferentiableAdapter,
        StateSpaceProtocol,
        SVARDifferentiableAdapter,
        TradeDifferentiableAdapter,
        wrap_differentiable_model,
    )
    from .results import (
        DiagnosticEnvelope,
        TabularResultProtocol,
        _TabularResultMixin,
        attach_tabular_methods,
        dataclass_to_summary_frame,
        extract_diagnostics_record,
    )

__all__ = [
    "ContinuationAttempt",
    "EquilibriumBranchResult",
    "EquilibriumFold",
    "continue_equilibrium",
    "EquilibriumSystem",
    "EquilibriumLinearization",
    "EquilibriumSensitivityResult",
    "linearize_equilibrium",
    "DifferentiableModel",
    "StateSpaceProtocol",
    "DSGEDifferentiableAdapter",
    "DynamicModelDifferentiableAdapter",
    "HANKDAGDifferentiableAdapter",
    "DFMDifferentiableAdapter",
    "SVARDifferentiableAdapter",
    "TradeDifferentiableAdapter",
    "SpatialDifferentiableAdapter",
    "wrap_differentiable_model",
    "TabularResultProtocol",
    "_TabularResultMixin",
    "DiagnosticEnvelope",
    "attach_tabular_methods",
    "dataclass_to_summary_frame",
    "extract_diagnostics_record",
]

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    "ContinuationAttempt": (".continuation", "ContinuationAttempt"),
    "EquilibriumBranchResult": (".continuation", "EquilibriumBranchResult"),
    "EquilibriumFold": (".continuation", "EquilibriumFold"),
    "continue_equilibrium": (".continuation", "continue_equilibrium"),
    "EquilibriumSystem": (".equilibrium", "EquilibriumSystem"),
    "EquilibriumLinearization": (".equilibrium", "EquilibriumLinearization"),
    "EquilibriumSensitivityResult": (".equilibrium", "EquilibriumSensitivityResult"),
    "linearize_equilibrium": (".equilibrium", "linearize_equilibrium"),
    "DifferentiableModel": (".protocol", "DifferentiableModel"),
    "StateSpaceProtocol": (".protocol", "StateSpaceProtocol"),
    "DSGEDifferentiableAdapter": (".protocol", "DSGEDifferentiableAdapter"),
    "DynamicModelDifferentiableAdapter": (".protocol", "DynamicModelDifferentiableAdapter"),
    "HANKDAGDifferentiableAdapter": (".protocol", "HANKDAGDifferentiableAdapter"),
    "DFMDifferentiableAdapter": (".protocol", "DFMDifferentiableAdapter"),
    "SVARDifferentiableAdapter": (".protocol", "SVARDifferentiableAdapter"),
    "TradeDifferentiableAdapter": (".protocol", "TradeDifferentiableAdapter"),
    "SpatialDifferentiableAdapter": (".protocol", "SpatialDifferentiableAdapter"),
    "wrap_differentiable_model": (".protocol", "wrap_differentiable_model"),
    "TabularResultProtocol": (".results", "TabularResultProtocol"),
    "_TabularResultMixin": (".results", "_TabularResultMixin"),
    "DiagnosticEnvelope": (".results", "DiagnosticEnvelope"),
    "attach_tabular_methods": (".results", "attach_tabular_methods"),
    "dataclass_to_summary_frame": (".results", "dataclass_to_summary_frame"),
    "extract_diagnostics_record": (".results", "extract_diagnostics_record"),
}

_COMPAT_SUBMODULES = frozenset({"continuation", "equilibrium", "protocol", "results", "_native_likelihoods"})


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
