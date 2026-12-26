"""DSGE primitives for puremacro.

Includes:
- Klein (2000) QZ solver for linear rational-expectations models.
- ``build``: write equilibrium conditions as a Python function and get a
  solved first-order approximation back, with the Jacobians taken by
  complex-step differentiation (no hand-derived matrices, no Dynare).
- Sims (2002) gensys solver (equivalent, model-agnostic input form).
- Bayesian estimation engine (random-walk Metropolis-Hastings, NUTS, SMC) +
  model-agnostic priors framework.
- Smets-Wouters (2007) reference model + bundled US dataset.
- Matrix-free stacked-time Newton-Krylov for perfect-foresight systems
  (``solve_stacked_newton_krylov``; also available through
  ``solve_perfect_foresight`` and ``extended_path`` with
  ``linear_solver="krylov"``).

For likelihood-based estimation, pair the state-space form returned by
``make_state_space`` (model-specific) with ``puremacro.dsge.estimate_dsge``.
"""
from __future__ import annotations

import types as _types
from typing import TYPE_CHECKING, Any

from puremacro._lazy_init import bind_lazy_exports

if TYPE_CHECKING:
    from . import (
        dynare_results,
        estimate,
        gertler_karadi,
        hank,
        hank_nonlinear,
        macro,
        marginal,
        markov_switching,
        mode,
        news,
        observation,
        pac,
        parity,
        priors,
        risky_steady_state,
        smets_wouters,
        smoother,
        ssj_policy,
        widgets,
    )
    from ._band_variance import BandVarianceResult, band_variance_decomposition
    from ._commitment import read_commitment
    from ._deterministic_execution import PerfectForesightSetup
    from ._dynare_replay import DynareReplayResult, replay_dynare
    from ._estimated_params import (
        EstimatedParams,
        EstimatedParamSpec,
        parse_estimated_params,
        parse_estimated_params_bounds,
        parse_estimated_params_init,
    )
    from ._gradients import ScoreDiagnosticsResult
    from ._mod_execution import ModCompatibilityError, ModExecutionError
    from ._moments import one_sided_hp_filter
    from ._native_dynare import DynareRun, run_dynare
    from ._ordered_estimation import (
        OrderedLikelihoodResult,
        OrderedPosteriorResult,
        sw07_likelihood_program,
    )
    from ._ordered_forecast import OrderedForecastResult
    from ._pac import (
        PACFit,
        PACSolution,
        PACTargetComponent,
        PACTargetInfo,
        estimate_pac_iterative_ols,
        estimate_pac_nls,
        inspect_pac,
        read_pac,
        run_pac,
    )
    from ._results import (
        BayesianIRFResult,
        ConditionalForecastResult,
        DSGEForecastResult,
        DSGEPosteriorResult,
        DiagnosticFinding,
        DiscretionaryPolicyResult,
        Dynare2ndDR,
        DynareCommandInvocation,
        DynareCommandResults,
        DynareDR,
        EigenvalueTable,
        ExtendedPathResult,
        HANKResult,
        IdentificationResult,
        ModeCheckResult,
        ModelDiagnosticsResult,
        ModelParityResult,
        NUTSResult,
        OSRResult,
        ParityDashboardResult,
        PolicyResult,
        PriorPredictiveResult,
        SW07PosteriorResult,
        ShockDecompositionResult,
        SmootherResult,
        StochSimulResult,
        TheoreticalMomentsResult,
    )
    from .adaptive import AdaptiveGridResult, solve_adaptive_grid
    from .bayesian import (
        BayesianEstimationResult,
        bayesian_irf,
        estimate_dsge_bayesian,
        prior_predictive,
    )
    from .build import LinearModel, ModelError, SteadyStateError, build
    from .conditional import conditional_forecast
    from .decomposition import (
        FEVDResult,
        ShockDecompResult,
        compute_fevd,
        compute_shock_decomposition,
    )
    from .diagnostics import check, model_diagnostics, resid
    from .dsge_var import DSGEVARResult, estimate_dsge_var
    from .dynare import (
        DynareFeatureError,
        _linear_model_stoch_simul,
        _orig_stoch_simul,
        build_dynare,
        load_dynare_mod,
        load_mod,
        parse_mod,
        solve_dynare_2nd_order,
    )
    from .dynare_results import load_dynare_dr, load_dynare_moments, load_fevd, load_irfs
    from .estimate import estimate_dsge
    from .extended_path import extended_path
    from .gertler_karadi import (
        GK2011_PARAMS,
        GertlerKaradiResult,
        build_gertler_karadi_model,
        solve_gertler_karadi,
        solve_steady_state,
    )
    from .global_solution import (
        EquilibriumPolicy,
        EquilibriumProblem,
        PolicyAudit,
        PolicyRefinementResult,
        TimeIterationResult,
        audit_policy,
        compare_policies,
        gaussian_quadrature,
        refine_time_iteration,
        solve_adaptive_time_iteration,
        solve_time_iteration,
    )
    from .hank import HANKModel, load_hank_mod, solve_hank_bridge
    from .hank_estimate import (
        HANKEstimationResult,
        estimate_hank_irf_matching,
        estimate_hank_whittle,
        hank_loglik_whittle,
    )
    from .hank_nonlinear import (
        HANKAggregateRiskResult,
        NonlinearHANKTransitionResult,
        build_canonical_hank_dag,
        solve_hank_aggregate_risk_order2,
        solve_hank_nonlinear_transition,
    )
    from .identification import identification
    from .inspection import (
        ModInspectionReport,
        ModIssue,
        ModSourceSpan,
        ModStatement,
        inspect_mod,
    )
    from .klein import BlanchardKahnError, KleinSolution, klein_solve
    from .local_accuracy import LocalDiagnostics, diagnose_perturbation, evaluate_perturbation
    from .local_global import LocalDecisionRule, LocalGlobalResult, solve_local_global
    from .macro import DynareMacroError, Scope, preprocess_macro
    from .marginal import (
        HarmonicMeanResult,
        harmonic_mean_mdd,
        laplace_mdd,
        model_comparison,
    )
    from .markov_switching import MSDSGEResult, solve_ms_dsge
    from .mode import cmaes, csminwel, find_mode, mode_check
    from .model import NonlinearModel, read_mod
    from .news import (
        NewsDecompositionResult,
        NewsIRFResult,
        decompose_news,
        news_irf,
        plot_news_vs_surprise,
    )
    from .nuts import nuts_sample
    from .observation import make_state_space_from_varobs
    from .occbin import (
        DifferentiableOccBinResult,
        OccBinConstraint,
        OccBinResult,
        Phi_tau,
        d_smax_tau,
        d_smin_tau,
        d_smooth_max,
        d_smooth_min,
        fischer_burmeister,
        grad_fischer_burmeister,
        smax_tau,
        smin_tau,
        smooth_max,
        smooth_min,
        solve_differentiable_occbin,
        solve_multiconstraint_occbin,
        solve_occbin,
        solve_pruned_occbin,
    )
    from .occbin_mod import OccBinMod, OccBinModResult, inspect_occbin, read_occbin_mod
    from .occbin_nonlinear import NonlinearOccBinResult, solve_nonlinear_occbin
    from .parity import compare_model_to_dynare, run_parity_suite, verify_dynare_parity
    from .particle_filter import (
        ParticleFilterResult,
        StochasticVolatilitySpec,
        multinomial_resample,
        particle_filter,
        residual_resample,
        stratified_resample,
        systematic_resample,
    )
    from .paths import LocalGlobalPaths, simulate_local_global
    from .perfect_foresight import PerfectForesightResult, solve_perfect_foresight
    from .policy import discretionary_policy, lq_commitment, optimal_policy, osr
    from .priors import (
        BetaPrior,
        GammaPrior,
        InvGammaPrior,
        NormalPrior,
        Prior,
        UniformPrior,
        WeibullPrior,
    )
    from .projection import ProjectionResult, solve_projection
    from .pruning import (
        Dynare3rdDR,
        PrunedDSGESolution,
        PrunedSimulationResult,
        canonical_growth_2nd_order,
    )
    from .recursive_mod import read_recursive_mod, solve_recursive_mod
    from .risky_steady_state import (
        PrecautionaryOBCResult,
        RiskySteadyStateResult,
        solve_precautionary_obc,
        solve_risky_steady_state,
    )
    from .shock_groups import shock_groups_decomposition
    from .smoother import forecast_model, smooth_model
    from .ssj_dag import BlockDAG, HetBlock, SSJDAGResult, SimpleBlock, SolvedBlock
    from .ssj_policy import (
        SSJOSRResult,
        SSJPolicyResult,
        ssj_osr,
        ssj_ramsey,
        ssj_welfare_decomposition,
    )
    from .stacked_adjoint import StackedLinearization, linearize_stacked
    from .stacked_newton import (
        BlockTridiagonalPreconditioner,
        HorizonComparison,
        StackedNewtonError,
        StackedNewtonResult,
        StackedProblem,
        StructuredBlockTridiagonalPreconditioner,
        compare_stacked_horizons,
        preconditioned_lgmres,
        simulate_stacked_surprise_shocks,
        solve_stacked_newton_krylov,
    )
    from .steady import (
        StructuralSingularityError,
        StructuralSingularityWarning,
        allow_structural_singularity,
        steady,
    )
    from .structure import ModelStructure, model_structure
    from .sw07_benchmark import SW07Benchmark, benchmark_sw07
    from .sw07_data import load_sw07_data
    from .sw07_estimate import estimate_sw07
    from .sw07_marginal import (
        SW07MarginalLikelihoodResult,
        sw07_laplace_mdd,
        sw07_log_posterior,
    )
    from .transitions import (
        ShockAnnouncement,
        TransitionResult,
        solve_announced_path,
        solve_transition,
    )
    from .validation_scorecard import (
        IRFScorecardResult,
        PriorPosteriorComparisonResult,
        prior_posterior_comparison,
        score_irf_against_targets,
    )
    from .widgets import InteractiveIRFResult, interactive_irf
    from .workbench import (
        DSGEAccuracyDashboard,
        DSGEComparison,
        DSGEFailure,
        DSGERun,
        DSGERunControl,
        DSGEWorkbench,
        solution_accuracy,
    )


__all__ = [
    "read_recursive_mod", "solve_recursive_mod",
    "LocalDecisionRule", "LocalGlobalResult", "solve_local_global",
    "AdaptiveGridResult", "solve_adaptive_grid", "LocalGlobalPaths", "simulate_local_global",
    "DSGEWorkbench", "DSGERun", "DSGEComparison", "DSGEAccuracyDashboard",
    "DSGEFailure", "DSGERunControl", "solution_accuracy",
    "NonlinearModel", "read_mod", "read_pac", "run_pac", "inspect_pac", "pac",
    "PACSolution", "PACFit", "PACTargetComponent", "PACTargetInfo",
    "estimate_pac_nls", "estimate_pac_iterative_ols",
    "read_commitment", "ModelStructure", "model_structure",
    "ProjectionResult", "solve_projection",
    "OccBinMod", "OccBinModResult", "read_occbin_mod", "inspect_occbin",
    "PerfectForesightSetup",
    "EquilibriumProblem", "EquilibriumPolicy", "TimeIterationResult", "PolicyAudit",
    "PolicyRefinementResult", "gaussian_quadrature", "solve_time_iteration",
    "audit_policy", "compare_policies", "refine_time_iteration",
    "solve_adaptive_time_iteration",
    "LocalDiagnostics", "evaluate_perturbation", "diagnose_perturbation",
    "TransitionResult", "ShockAnnouncement", "solve_transition", "solve_announced_path",
    "inspect_mod", "ModInspectionReport", "ModStatement", "ModIssue", "ModSourceSpan",
    "ModCompatibilityError", "ModExecutionError", "DynareCommandResults", "DynareCommandInvocation",
    "klein_solve", "KleinSolution", "BlanchardKahnError",
    "build", "LinearModel", "ModelError", "SteadyStateError",
    "steady", "StructuralSingularityError", "StructuralSingularityWarning",
    "allow_structural_singularity",
    "DSGEPosteriorResult", "SW07PosteriorResult", "NUTSResult", "BayesianEstimationResult",
    "ScoreDiagnosticsResult", "nuts_sample",
    "DynareDR", "Dynare2ndDR", "Dynare3rdDR", "TheoreticalMomentsResult", "StochSimulResult",
    "build_dynare", "parse_mod", "load_mod", "load_dynare_mod", "solve_dynare_2nd_order",
    "DynareFeatureError",
    "PerfectForesightResult", "solve_perfect_foresight",
    # --- Stacked-time Newton-Krylov (opt-in perfect-foresight core) ---------
    "StackedProblem", "BlockTridiagonalPreconditioner", "StructuredBlockTridiagonalPreconditioner",
    "preconditioned_lgmres", "solve_stacked_newton_krylov", "simulate_stacked_surprise_shocks", "compare_stacked_horizons",
    "StackedNewtonResult", "HorizonComparison", "StackedNewtonError",
    "StackedLinearization", "linearize_stacked",
    "OccBinConstraint", "OccBinResult", "solve_occbin", "solve_multiconstraint_occbin", "solve_pruned_occbin",
    "solve_gertler_karadi", "GertlerKaradiResult", "GK2011_PARAMS", "solve_steady_state", "build_gertler_karadi_model",
    "estimate_dsge", "estimate_dsge_bayesian", "estimate_sw07",
    "load_sw07_data", "sw07_laplace_mdd", "sw07_log_posterior", "SW07MarginalLikelihoodResult",
    "PrunedDSGESolution", "PrunedSimulationResult", "canonical_growth_2nd_order",
    "BandVarianceResult", "band_variance_decomposition",
    "FEVDResult", "ShockDecompResult", "compute_fevd", "compute_shock_decomposition",
    "Prior", "BetaPrior", "InvGammaPrior", "NormalPrior", "GammaPrior", "UniformPrior",
    "WeibullPrior",
    # --- 2.6.0: .mod file to posterior -----------------------------------
    "EstimatedParams", "EstimatedParamSpec", "parse_estimated_params",
    "parse_estimated_params_init", "parse_estimated_params_bounds",
    "make_state_space_from_varobs",
    "SmootherResult", "DSGEForecastResult", "smooth_model", "forecast_model",
    "find_mode", "mode_check", "csminwel", "cmaes", "ModeCheckResult",
    "laplace_mdd", "harmonic_mean_mdd", "model_comparison", "HarmonicMeanResult",
    "marginal", "mode", "observation", "smoother",
    "priors",
    # --- 2.6.0: DSGE Diagnostics & Residuals ------------------------------
    "check", "resid", "model_diagnostics",
    "EigenvalueTable", "ModelDiagnosticsResult", "DiagnosticFinding",
    # --- 2.6.0: Parameter Identification Analysis ------------------------
    "identification", "IdentificationResult",
    # --- 2.6.0: Optimal Simple Rules & Policy Regimes --------------------
    "osr", "discretionary_policy", "lq_commitment", "optimal_policy",
    "OSRResult", "PolicyResult", "DiscretionaryPolicyResult",
    # --- 2.9.0: stoch_simul Filtering & Simulation Surface ---------------
    "one_sided_hp_filter",
    # --- 2.9.0: Extended Path (Fair-Taylor 1983) -------------------------
    "extended_path", "ExtendedPathResult",
    # --- 2.9.0: Tier 3 Surface -------------------------------------------
    "conditional_forecast", "ConditionalForecastResult",
    "shock_groups_decomposition", "ShockDecompositionResult",
    "bayesian_irf", "BayesianIRFResult",
    "prior_predictive", "PriorPredictiveResult",
    # --- 2.9.0: Dynare Parity Dashboard & CLI ----------------------------
    "OrderedForecastResult", "OrderedLikelihoodResult", "OrderedPosteriorResult", "sw07_likelihood_program",
    "SW07Benchmark", "benchmark_sw07",
    "DynareReplayResult", "replay_dynare",
    "DynareRun", "run_dynare",
    "verify_dynare_parity", "compare_model_to_dynare", "run_parity_suite",
    "load_dynare_dr", "load_dynare_moments", "load_irfs", "load_fevd",
    "ParityDashboardResult", "ModelParityResult",
    "dynare_results", "parity",
    # --- 3.0.0: Sequence-Space HANK Bridge -------------------------------
    "HANKModel", "HANKResult", "load_hank_mod", "solve_hank_bridge",
    "hank",
    # --- Dynare Macro Processor & Interactive Widgets --------------------
    "preprocess_macro", "DynareMacroError", "Scope",
    "interactive_irf", "InteractiveIRFResult",
    "macro", "widgets",
    # --- Del Negro & Schorfheide (2004) DSGE-VAR Hybrid Modeling ---------
    "estimate_dsge_var", "DSGEVARResult",
    # --- Milestone 3: News & Anticipated Shocks Engine -------------------
    "NewsIRFResult", "NewsDecompositionResult", "news_irf", "decompose_news", "plot_news_vs_surprise",
    "news",
    # --- Phase D: Particle Filtering & Markov-Switching DSGE -------------
    "particle_filter", "ParticleFilterResult", "StochasticVolatilitySpec",
    "systematic_resample", "stratified_resample", "residual_resample", "multinomial_resample",
    "solve_ms_dsge", "MSDSGEResult",
    "markov_switching",
    # --- Sequence-Space DAG, Whittle HANK Estimation & Nonlinear OccBin ---
    "SimpleBlock", "HetBlock", "SolvedBlock", "BlockDAG", "SSJDAGResult",
    "HANKEstimationResult", "hank_loglik_whittle", "estimate_hank_whittle", "estimate_hank_irf_matching",
    "NonlinearOccBinResult", "solve_nonlinear_occbin",
    # --- Track II.3: Global Nonlinear HANK with Aggregate Risk -----------
    "NonlinearHANKTransitionResult", "HANKAggregateRiskResult",
    "solve_hank_nonlinear_transition", "solve_hank_aggregate_risk_order2",
    "build_canonical_hank_dag", "hank_nonlinear",
    # --- Track 1.3: Sequence-Space Optimal Policy & Risky Steady State ---
    "SSJPolicyResult", "SSJOSRResult", "ssj_ramsey", "ssj_osr", "ssj_welfare_decomposition",
    "RiskySteadyStateResult", "PrecautionaryOBCResult", "solve_risky_steady_state", "solve_precautionary_obc",
    "ssj_policy", "risky_steady_state",
    "PriorPosteriorComparisonResult", "IRFScorecardResult",
    "prior_posterior_comparison", "score_irf_against_targets",
]


class _EstimateModule(_types.ModuleType):
    """Module proxy allowing ``puremacro.dsge.estimate`` to act as both module and callable function."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        from .estimate import estimate as _estimate_func

        return _estimate_func(*args, **kwargs)


_PARTICLE_FILTER_ATTRS = (
    "particle_filter",
    "ParticleFilterResult",
    "StochasticVolatilitySpec",
    "systematic_resample",
    "stratified_resample",
    "residual_resample",
    "multinomial_resample",
)


def _post_resolve(name: str, val: Any, mod: _types.ModuleType) -> Any:
    if name == "estimate" and isinstance(val, _types.ModuleType):
        if not isinstance(val, _EstimateModule):
            val.__class__ = _EstimateModule
        return val
    if name == "particle_filter":
        for attr in _PARTICLE_FILTER_ATTRS:
            setattr(val, attr, getattr(mod, attr))
        return val
    return val


_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    # .klein
    "BlanchardKahnError": (".klein", "BlanchardKahnError"),
    "KleinSolution": (".klein", "KleinSolution"),
    "klein_solve": (".klein", "klein_solve"),
    # .build
    "LinearModel": (".build", "LinearModel"),
    "ModelError": (".build", "ModelError"),
    "SteadyStateError": (".build", "SteadyStateError"),
    "build": (".build", "build"),
    # .steady
    "StructuralSingularityError": (".steady", "StructuralSingularityError"),
    "StructuralSingularityWarning": (".steady", "StructuralSingularityWarning"),
    "allow_structural_singularity": (".steady", "allow_structural_singularity"),
    "steady": (".steady", "steady"),
    # ._moments
    "one_sided_hp_filter": ("._moments", "one_sided_hp_filter"),
    # ._results
    "DSGEPosteriorResult": ("._results", "DSGEPosteriorResult"),
    "SW07PosteriorResult": ("._results", "SW07PosteriorResult"),
    "NUTSResult": ("._results", "NUTSResult"),
    "HANKResult": ("._results", "HANKResult"),
    "DynareDR": ("._results", "DynareDR"),
    "Dynare2ndDR": ("._results", "Dynare2ndDR"),
    "TheoreticalMomentsResult": ("._results", "TheoreticalMomentsResult"),
    "StochSimulResult": ("._results", "StochSimulResult"),
    "DynareCommandResults": ("._results", "DynareCommandResults"),
    "DynareCommandInvocation": ("._results", "DynareCommandInvocation"),
    "SmootherResult": ("._results", "SmootherResult"),
    "DSGEForecastResult": ("._results", "DSGEForecastResult"),
    "ModeCheckResult": ("._results", "ModeCheckResult"),
    "DiagnosticFinding": ("._results", "DiagnosticFinding"),
    "EigenvalueTable": ("._results", "EigenvalueTable"),
    "ModelDiagnosticsResult": ("._results", "ModelDiagnosticsResult"),
    "IdentificationResult": ("._results", "IdentificationResult"),
    "OSRResult": ("._results", "OSRResult"),
    "PolicyResult": ("._results", "PolicyResult"),
    "DiscretionaryPolicyResult": ("._results", "DiscretionaryPolicyResult"),
    "ExtendedPathResult": ("._results", "ExtendedPathResult"),
    "ConditionalForecastResult": ("._results", "ConditionalForecastResult"),
    "ShockDecompositionResult": ("._results", "ShockDecompositionResult"),
    "BayesianIRFResult": ("._results", "BayesianIRFResult"),
    "PriorPredictiveResult": ("._results", "PriorPredictiveResult"),
    "ModelParityResult": ("._results", "ModelParityResult"),
    "ParityDashboardResult": ("._results", "ParityDashboardResult"),
    # .dsge_var
    "DSGEVARResult": (".dsge_var", "DSGEVARResult"),
    "estimate_dsge_var": (".dsge_var", "estimate_dsge_var"),
    # .hank
    "HANKModel": (".hank", "HANKModel"),
    "load_hank_mod": (".hank", "load_hank_mod"),
    "solve_hank_bridge": (".hank", "solve_hank_bridge"),
    "hank": (".hank", None),
    # ._ordered_forecast & ._ordered_estimation
    "OrderedForecastResult": ("._ordered_forecast", "OrderedForecastResult"),
    "OrderedLikelihoodResult": ("._ordered_estimation", "OrderedLikelihoodResult"),
    "OrderedPosteriorResult": ("._ordered_estimation", "OrderedPosteriorResult"),
    "sw07_likelihood_program": ("._ordered_estimation", "sw07_likelihood_program"),
    # .sw07_benchmark
    "SW07Benchmark": (".sw07_benchmark", "SW07Benchmark"),
    "benchmark_sw07": (".sw07_benchmark", "benchmark_sw07"),
    # ._dynare_replay & ._native_dynare
    "DynareReplayResult": ("._dynare_replay", "DynareReplayResult"),
    "replay_dynare": ("._dynare_replay", "replay_dynare"),
    "DynareRun": ("._native_dynare", "DynareRun"),
    "run_dynare": ("._native_dynare", "run_dynare"),
    # .parity & .dynare_results
    "verify_dynare_parity": (".parity", "verify_dynare_parity"),
    "compare_model_to_dynare": (".parity", "compare_model_to_dynare"),
    "run_parity_suite": (".parity", "run_parity_suite"),
    "parity": (".parity", None),
    "load_dynare_dr": (".dynare_results", "load_dynare_dr"),
    "load_dynare_moments": (".dynare_results", "load_dynare_moments"),
    "load_irfs": (".dynare_results", "load_irfs"),
    "load_fevd": (".dynare_results", "load_fevd"),
    "dynare_results": (".dynare_results", None),
    # .conditional & .shock_groups
    "conditional_forecast": (".conditional", "conditional_forecast"),
    "shock_groups_decomposition": (".shock_groups", "shock_groups_decomposition"),
    # .bayesian
    "bayesian_irf": (".bayesian", "bayesian_irf"),
    "prior_predictive": (".bayesian", "prior_predictive"),
    "BayesianEstimationResult": (".bayesian", "BayesianEstimationResult"),
    "estimate_dsge_bayesian": (".bayesian", "estimate_dsge_bayesian"),
    # .diagnostics & .identification & .policy
    "check": (".diagnostics", "check"),
    "resid": (".diagnostics", "resid"),
    "model_diagnostics": (".diagnostics", "model_diagnostics"),
    "identification": (".identification", "identification"),
    "osr": (".policy", "osr"),
    "discretionary_policy": (".policy", "discretionary_policy"),
    "lq_commitment": (".policy", "lq_commitment"),
    "optimal_policy": (".policy", "optimal_policy"),
    # .estimate & .nuts & ._gradients
    "estimate_dsge": (".estimate", "estimate_dsge"),
    "estimate": (".estimate", None),
    "nuts_sample": (".nuts", "nuts_sample"),
    "ScoreDiagnosticsResult": ("._gradients", "ScoreDiagnosticsResult"),
    # .sw07_*
    "estimate_sw07": (".sw07_estimate", "estimate_sw07"),
    "load_sw07_data": (".sw07_data", "load_sw07_data"),
    "SW07MarginalLikelihoodResult": (".sw07_marginal", "SW07MarginalLikelihoodResult"),
    "sw07_laplace_mdd": (".sw07_marginal", "sw07_laplace_mdd"),
    "sw07_log_posterior": (".sw07_marginal", "sw07_log_posterior"),
    "smets_wouters": (".smets_wouters", None),
    # .pruning
    "Dynare3rdDR": (".pruning", "Dynare3rdDR"),
    "PrunedDSGESolution": (".pruning", "PrunedDSGESolution"),
    "PrunedSimulationResult": (".pruning", "PrunedSimulationResult"),
    "canonical_growth_2nd_order": (".pruning", "canonical_growth_2nd_order"),
    # .macro & .widgets
    "DynareMacroError": (".macro", "DynareMacroError"),
    "Scope": (".macro", "Scope"),
    "preprocess_macro": (".macro", "preprocess_macro"),
    "macro": (".macro", None),
    "InteractiveIRFResult": (".widgets", "InteractiveIRFResult"),
    "interactive_irf": (".widgets", "interactive_irf"),
    "widgets": (".widgets", None),
    # .dynare
    "DynareFeatureError": (".dynare", "DynareFeatureError"),
    "build_dynare": (".dynare", "build_dynare"),
    "parse_mod": (".dynare", "parse_mod"),
    "load_mod": (".dynare", "load_mod"),
    "load_dynare_mod": (".dynare", "load_dynare_mod"),
    "solve_dynare_2nd_order": (".dynare", "solve_dynare_2nd_order"),
    "_orig_stoch_simul": (".dynare", "_orig_stoch_simul"),
    "_linear_model_stoch_simul": (".dynare", "_linear_model_stoch_simul"),
    # .inspection & .model & .pac & ._commitment & .structure
    "inspect_mod": (".inspection", "inspect_mod"),
    "ModInspectionReport": (".inspection", "ModInspectionReport"),
    "ModStatement": (".inspection", "ModStatement"),
    "ModIssue": (".inspection", "ModIssue"),
    "ModSourceSpan": (".inspection", "ModSourceSpan"),
    "NonlinearModel": (".model", "NonlinearModel"),
    "read_mod": (".model", "read_mod"),
    "read_pac": (".pac", "read_pac"),
    "run_pac": (".pac", "run_pac"),
    "inspect_pac": (".pac", "inspect_pac"),
    "PACSolution": (".pac", "PACSolution"),
    "PACFit": (".pac", "PACFit"),
    "PACTargetComponent": (".pac", "PACTargetComponent"),
    "PACTargetInfo": (".pac", "PACTargetInfo"),
    "estimate_pac_nls": (".pac", "estimate_pac_nls"),
    "estimate_pac_iterative_ols": (".pac", "estimate_pac_iterative_ols"),
    "pac": (".pac", None),
    "read_commitment": ("._commitment", "read_commitment"),
    "ModelStructure": (".structure", "ModelStructure"),
    "model_structure": (".structure", "model_structure"),
    # .projection & .occbin_mod & .global_solution
    "ProjectionResult": (".projection", "ProjectionResult"),
    "solve_projection": (".projection", "solve_projection"),
    "OccBinMod": (".occbin_mod", "OccBinMod"),
    "OccBinModResult": (".occbin_mod", "OccBinModResult"),
    "read_occbin_mod": (".occbin_mod", "read_occbin_mod"),
    "inspect_occbin": (".occbin_mod", "inspect_occbin"),
    "EquilibriumProblem": (".global_solution", "EquilibriumProblem"),
    "EquilibriumPolicy": (".global_solution", "EquilibriumPolicy"),
    "TimeIterationResult": (".global_solution", "TimeIterationResult"),
    "PolicyAudit": (".global_solution", "PolicyAudit"),
    "PolicyRefinementResult": (".global_solution", "PolicyRefinementResult"),
    "gaussian_quadrature": (".global_solution", "gaussian_quadrature"),
    "solve_time_iteration": (".global_solution", "solve_time_iteration"),
    "audit_policy": (".global_solution", "audit_policy"),
    "compare_policies": (".global_solution", "compare_policies"),
    "refine_time_iteration": (".global_solution", "refine_time_iteration"),
    "solve_adaptive_time_iteration": (".global_solution", "solve_adaptive_time_iteration"),
    # .recursive_mod & .local_global & .adaptive & .paths & .local_accuracy & .transitions
    "read_recursive_mod": (".recursive_mod", "read_recursive_mod"),
    "solve_recursive_mod": (".recursive_mod", "solve_recursive_mod"),
    "LocalDecisionRule": (".local_global", "LocalDecisionRule"),
    "LocalGlobalResult": (".local_global", "LocalGlobalResult"),
    "solve_local_global": (".local_global", "solve_local_global"),
    "AdaptiveGridResult": (".adaptive", "AdaptiveGridResult"),
    "solve_adaptive_grid": (".adaptive", "solve_adaptive_grid"),
    "LocalGlobalPaths": (".paths", "LocalGlobalPaths"),
    "simulate_local_global": (".paths", "simulate_local_global"),
    "LocalDiagnostics": (".local_accuracy", "LocalDiagnostics"),
    "evaluate_perturbation": (".local_accuracy", "evaluate_perturbation"),
    "diagnose_perturbation": (".local_accuracy", "diagnose_perturbation"),
    "TransitionResult": (".transitions", "TransitionResult"),
    "ShockAnnouncement": (".transitions", "ShockAnnouncement"),
    "solve_transition": (".transitions", "solve_transition"),
    "solve_announced_path": (".transitions", "solve_announced_path"),
    # ._deterministic_execution & ._mod_execution & .perfect_foresight & .extended_path
    "PerfectForesightSetup": ("._deterministic_execution", "PerfectForesightSetup"),
    "ModCompatibilityError": ("._mod_execution", "ModCompatibilityError"),
    "ModExecutionError": ("._mod_execution", "ModExecutionError"),
    "PerfectForesightResult": (".perfect_foresight", "PerfectForesightResult"),
    "solve_perfect_foresight": (".perfect_foresight", "solve_perfect_foresight"),
    "extended_path": (".extended_path", "extended_path"),
    # .stacked_newton & .stacked_adjoint
    "BlockTridiagonalPreconditioner": (".stacked_newton", "BlockTridiagonalPreconditioner"),
    "HorizonComparison": (".stacked_newton", "HorizonComparison"),
    "StackedNewtonError": (".stacked_newton", "StackedNewtonError"),
    "StackedNewtonResult": (".stacked_newton", "StackedNewtonResult"),
    "StackedProblem": (".stacked_newton", "StackedProblem"),
    "StructuredBlockTridiagonalPreconditioner": (".stacked_newton", "StructuredBlockTridiagonalPreconditioner"),
    "compare_stacked_horizons": (".stacked_newton", "compare_stacked_horizons"),
    "preconditioned_lgmres": (".stacked_newton", "preconditioned_lgmres"),
    "simulate_stacked_surprise_shocks": (".stacked_newton", "simulate_stacked_surprise_shocks"),
    "solve_stacked_newton_krylov": (".stacked_newton", "solve_stacked_newton_krylov"),
    "StackedLinearization": (".stacked_adjoint", "StackedLinearization"),
    "linearize_stacked": (".stacked_adjoint", "linearize_stacked"),
    # .occbin
    "OccBinConstraint": (".occbin", "OccBinConstraint"),
    "OccBinResult": (".occbin", "OccBinResult"),
    "DifferentiableOccBinResult": (".occbin", "DifferentiableOccBinResult"),
    "solve_occbin": (".occbin", "solve_occbin"),
    "solve_multiconstraint_occbin": (".occbin", "solve_multiconstraint_occbin"),
    "solve_differentiable_occbin": (".occbin", "solve_differentiable_occbin"),
    "solve_pruned_occbin": (".occbin", "solve_pruned_occbin"),
    "smin_tau": (".occbin", "smin_tau"),
    "smax_tau": (".occbin", "smax_tau"),
    "d_smax_tau": (".occbin", "d_smax_tau"),
    "d_smin_tau": (".occbin", "d_smin_tau"),
    "smooth_min": (".occbin", "smooth_min"),
    "smooth_max": (".occbin", "smooth_max"),
    "d_smooth_max": (".occbin", "d_smooth_max"),
    "d_smooth_min": (".occbin", "d_smooth_min"),
    "fischer_burmeister": (".occbin", "fischer_burmeister"),
    "grad_fischer_burmeister": (".occbin", "grad_fischer_burmeister"),
    "Phi_tau": (".occbin", "Phi_tau"),
    # .gertler_karadi
    "GK2011_PARAMS": (".gertler_karadi", "GK2011_PARAMS"),
    "GertlerKaradiResult": (".gertler_karadi", "GertlerKaradiResult"),
    "build_gertler_karadi_model": (".gertler_karadi", "build_gertler_karadi_model"),
    "solve_gertler_karadi": (".gertler_karadi", "solve_gertler_karadi"),
    "solve_steady_state": (".gertler_karadi", "solve_steady_state"),
    "gertler_karadi": (".gertler_karadi", None),
    # .priors
    "Prior": (".priors", "Prior"),
    "BetaPrior": (".priors", "BetaPrior"),
    "InvGammaPrior": (".priors", "InvGammaPrior"),
    "NormalPrior": (".priors", "NormalPrior"),
    "GammaPrior": (".priors", "GammaPrior"),
    "UniformPrior": (".priors", "UniformPrior"),
    "WeibullPrior": (".priors", "WeibullPrior"),
    "priors": (".priors", None),
    # ._band_variance & .decomposition & ._estimated_params
    "BandVarianceResult": ("._band_variance", "BandVarianceResult"),
    "band_variance_decomposition": ("._band_variance", "band_variance_decomposition"),
    "FEVDResult": (".decomposition", "FEVDResult"),
    "ShockDecompResult": (".decomposition", "ShockDecompResult"),
    "compute_fevd": (".decomposition", "compute_fevd"),
    "compute_shock_decomposition": (".decomposition", "compute_shock_decomposition"),
    "EstimatedParams": ("._estimated_params", "EstimatedParams"),
    "EstimatedParamSpec": ("._estimated_params", "EstimatedParamSpec"),
    "parse_estimated_params": ("._estimated_params", "parse_estimated_params"),
    "parse_estimated_params_bounds": ("._estimated_params", "parse_estimated_params_bounds"),
    "parse_estimated_params_init": ("._estimated_params", "parse_estimated_params_init"),
    # .observation & .smoother & .mode & .marginal
    "make_state_space_from_varobs": (".observation", "make_state_space_from_varobs"),
    "observation": (".observation", None),
    "forecast_model": (".smoother", "forecast_model"),
    "smooth_model": (".smoother", "smooth_model"),
    "smoother": (".smoother", None),
    "cmaes": (".mode", "cmaes"),
    "csminwel": (".mode", "csminwel"),
    "find_mode": (".mode", "find_mode"),
    "mode_check": (".mode", "mode_check"),
    "mode": (".mode", None),
    "HarmonicMeanResult": (".marginal", "HarmonicMeanResult"),
    "harmonic_mean_mdd": (".marginal", "harmonic_mean_mdd"),
    "laplace_mdd": (".marginal", "laplace_mdd"),
    "model_comparison": (".marginal", "model_comparison"),
    "marginal": (".marginal", None),
    # .news
    "NewsIRFResult": (".news", "NewsIRFResult"),
    "NewsDecompositionResult": (".news", "NewsDecompositionResult"),
    "news_irf": (".news", "news_irf"),
    "decompose_news": (".news", "decompose_news"),
    "plot_news_vs_surprise": (".news", "plot_news_vs_surprise"),
    "news": (".news", None),
    # .particle_filter & .markov_switching
    "ParticleFilterResult": (".particle_filter", "ParticleFilterResult"),
    "StochasticVolatilitySpec": (".particle_filter", "StochasticVolatilitySpec"),
    "multinomial_resample": (".particle_filter", "multinomial_resample"),
    "particle_filter": (".particle_filter", "particle_filter"),
    "residual_resample": (".particle_filter", "residual_resample"),
    "stratified_resample": (".particle_filter", "stratified_resample"),
    "systematic_resample": (".particle_filter", "systematic_resample"),
    "MSDSGEResult": (".markov_switching", "MSDSGEResult"),
    "solve_ms_dsge": (".markov_switching", "solve_ms_dsge"),
    "markov_switching": (".markov_switching", None),
    # .ssj_dag & .hank_estimate & .occbin_nonlinear
    "BlockDAG": (".ssj_dag", "BlockDAG"),
    "HetBlock": (".ssj_dag", "HetBlock"),
    "SSJDAGResult": (".ssj_dag", "SSJDAGResult"),
    "SimpleBlock": (".ssj_dag", "SimpleBlock"),
    "SolvedBlock": (".ssj_dag", "SolvedBlock"),
    "HANKEstimationResult": (".hank_estimate", "HANKEstimationResult"),
    "estimate_hank_irf_matching": (".hank_estimate", "estimate_hank_irf_matching"),
    "estimate_hank_whittle": (".hank_estimate", "estimate_hank_whittle"),
    "hank_loglik_whittle": (".hank_estimate", "hank_loglik_whittle"),
    "NonlinearOccBinResult": (".occbin_nonlinear", "NonlinearOccBinResult"),
    "solve_nonlinear_occbin": (".occbin_nonlinear", "solve_nonlinear_occbin"),
    # .hank_nonlinear & .ssj_policy & .risky_steady_state
    "HANKAggregateRiskResult": (".hank_nonlinear", "HANKAggregateRiskResult"),
    "NonlinearHANKTransitionResult": (".hank_nonlinear", "NonlinearHANKTransitionResult"),
    "build_canonical_hank_dag": (".hank_nonlinear", "build_canonical_hank_dag"),
    "solve_hank_aggregate_risk_order2": (".hank_nonlinear", "solve_hank_aggregate_risk_order2"),
    "solve_hank_nonlinear_transition": (".hank_nonlinear", "solve_hank_nonlinear_transition"),
    "hank_nonlinear": (".hank_nonlinear", None),
    "SSJOSRResult": (".ssj_policy", "SSJOSRResult"),
    "SSJPolicyResult": (".ssj_policy", "SSJPolicyResult"),
    "ssj_osr": (".ssj_policy", "ssj_osr"),
    "ssj_ramsey": (".ssj_policy", "ssj_ramsey"),
    "ssj_welfare_decomposition": (".ssj_policy", "ssj_welfare_decomposition"),
    "ssj_policy": (".ssj_policy", None),
    "PrecautionaryOBCResult": (".risky_steady_state", "PrecautionaryOBCResult"),
    "RiskySteadyStateResult": (".risky_steady_state", "RiskySteadyStateResult"),
    "solve_precautionary_obc": (".risky_steady_state", "solve_precautionary_obc"),
    "solve_risky_steady_state": (".risky_steady_state", "solve_risky_steady_state"),
    "risky_steady_state": (".risky_steady_state", None),
    # .workbench & .validation_scorecard
    "DSGEWorkbench": (".workbench", "DSGEWorkbench"),
    "DSGERun": (".workbench", "DSGERun"),
    "DSGEComparison": (".workbench", "DSGEComparison"),
    "DSGEAccuracyDashboard": (".workbench", "DSGEAccuracyDashboard"),
    "DSGEFailure": (".workbench", "DSGEFailure"),
    "DSGERunControl": (".workbench", "DSGERunControl"),
    "solution_accuracy": (".workbench", "solution_accuracy"),
    "IRFScorecardResult": (".validation_scorecard", "IRFScorecardResult"),
    "PriorPosteriorComparisonResult": (".validation_scorecard", "PriorPosteriorComparisonResult"),
    "prior_posterior_comparison": (".validation_scorecard", "prior_posterior_comparison"),
    "score_irf_against_targets": (".validation_scorecard", "score_irf_against_targets"),
}

__getattr__, __dir__ = bind_lazy_exports(
    __name__,
    globals(),
    _LAZY_EXPORTS,
    post_resolve=_post_resolve,
)
