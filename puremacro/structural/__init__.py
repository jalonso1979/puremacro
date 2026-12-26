"""Minimum-distance bridge from empirical moments to structural models."""

from .bridge import (
    AGSSensitivityResult,
    MomentTargets,
    StructuralFitResult,
    ags_sensitivity,
    fit_structural,
)
from .lp import lp_moment_targets
from .simulation import (
    MomentReplication,
    SimulationMomentError,
    SimulationPlan,
    SimulatedMoments,
    SMMFitResult,
    fit_simulated_moments,
    moment_error_covariance,
    simulate_moments,
)
from .bounds import BoundedMomentTestResult, bound_moment_test
from .candidates import MomentCandidateResult, test_moment_candidates
from .inversion import BoundedMomentSet, invert_bounded_moments
from .robust import (
    MomentConfidenceSet,
    MomentTestGridResult,
    MomentTestResult,
    QuadraticMomentCurve,
    evaluate_moment_grid,
    invert_quadratic_moments,
    moment_restriction_test,
    simulated_moment_test,
)

__all__ = [
    "AGSSensitivityResult",
    "MomentTargets",
    "MomentCandidateResult",
    "test_moment_candidates",
    "StructuralFitResult",
    "ags_sensitivity",
    "fit_structural",
    "lp_moment_targets",
    "MomentReplication",
    "SimulationMomentError",
    "SimulationPlan",
    "SimulatedMoments",
    "SMMFitResult",
    "fit_simulated_moments",
    "moment_error_covariance",
    "simulate_moments",
    "BoundedMomentTestResult",
    "BoundedMomentSet",
    "bound_moment_test",
    "invert_bounded_moments",
    "MomentConfidenceSet",
    "MomentTestGridResult",
    "MomentTestResult",
    "QuadraticMomentCurve",
    "evaluate_moment_grid",
    "invert_quadratic_moments",
    "moment_restriction_test",
    "simulated_moment_test",
]
