"""Explicit, reproducible time-series and panel studies and comparable result archives."""
from ._core import (
    StudyComparison, StudyResult, StudySpec, VariableSpec,
    compare_studies, run_study,
)
from ._archive import FORMAT_VERSION, load_study, save_study
from ._scenario import ScenarioSpec, ScenarioResult, record_scenario
from .spec_io import (
    STUDY_METHODS,
    StudyMethodContract,
    method_contract,
    spec_from_dict,
    spec_from_json,
    spec_to_dict,
    spec_to_json,
)
from .studio import (
    CounterfactualGrid,
    PolicyStudioCell,
    PolicyStudioResult,
    run_policy_studio,
)
from .robust import RobustPolicyComparison, compare_policy_payoffs

__all__ = [
    "FORMAT_VERSION",
    "STUDY_METHODS",
    "StudyMethodContract",
    "method_contract",
    "spec_to_dict",
    "spec_from_dict",
    "spec_to_json",
    "spec_from_json",
    "VariableSpec", "StudySpec", "StudyResult", "StudyComparison",
    "run_study", "compare_studies", "save_study", "load_study",
    "ScenarioSpec", "ScenarioResult", "record_scenario",
    "CounterfactualGrid",
    "PolicyStudioCell",
    "PolicyStudioResult",
    "run_policy_studio",
    "RobustPolicyComparison", "compare_policy_payoffs",
]
