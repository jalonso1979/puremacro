"""Declarative 14-method contract registry and JSON serialization for ``puremacro.study``.

Defines the allowlisted empirical identification methods supported by
:class:`~puremacro.study.StudySpec`, their estimand-compatibility contracts,
method-specific option validation, and strict RFC 8259 JSON serialization
without code evaluation or ``pickle``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._core import StudySpec

__all__ = [
    "STUDY_METHODS",
    "StudyMethodContract",
    "method_contract",
    "spec_from_dict",
    "spec_from_json",
    "spec_to_dict",
    "spec_to_json",
    "validate_method_options",
]


@dataclass(frozen=True)
class StudyMethodContract:
    """Econometric contract and estimand boundary for an allowlisted study method."""

    method: str
    family: str
    data_structure: str  # "time_series" | "panel" | "time_series_or_panel"
    response_convention: str  # "y[t+h]-y[t-1]" | "level_irf"
    estimand: str
    allowed_identifications: tuple[str, ...]
    min_lags: int
    requires_instruments: bool
    allows_controls: bool
    allows_ordering: bool
    allows_bootstrap: bool
    has_se_column: bool
    always_has_intervals: bool
    allowed_options: frozenset[str]


_RAW_CONTRACTS: tuple[StudyMethodContract, ...] = (
    StudyMethodContract(
        method="lp",
        family="lp",
        data_structure="time_series",
        response_convention="y[t+h]-y[t-1]",
        estimand="ts_conditional_lp",
        allowed_identifications=("observed_exogenous",),
        min_lags=0,
        requires_instruments=False,
        allows_controls=True,
        allows_ordering=False,
        allows_bootstrap=False,
        has_se_column=True,
        always_has_intervals=True,
        allowed_options=frozenset(),
    ),
    StudyMethodContract(
        method="la_lp",
        family="lp",
        data_structure="time_series",
        response_convention="y[t+h]-y[t-1]",
        estimand="ts_conditional_lp",
        allowed_identifications=("observed_exogenous",),
        min_lags=0,
        requires_instruments=False,
        allows_controls=True,
        allows_ordering=False,
        allows_bootstrap=False,
        has_se_column=True,
        always_has_intervals=True,
        allowed_options=frozenset({"extra_lags"}),
    ),
    StudyMethodContract(
        method="lp_iv",
        family="lp_iv",
        data_structure="time_series",
        response_convention="y[t+h]-y[t-1]",
        estimand="ts_iv_lp",
        allowed_identifications=("instrumental_variables", "external_instrument"),
        min_lags=0,
        requires_instruments=True,
        allows_controls=True,
        allows_ordering=False,
        allows_bootstrap=False,
        has_se_column=True,
        always_has_intervals=True,
        allowed_options=frozenset({"weak_iv_robust"}),
    ),
    StudyMethodContract(
        method="bayesian_lp",
        family="lp",
        data_structure="time_series",
        response_convention="y[t+h]-y[t-1]",
        estimand="ts_conditional_lp",
        allowed_identifications=("observed_exogenous",),
        min_lags=0,
        requires_instruments=False,
        allows_controls=True,
        allows_ordering=False,
        allows_bootstrap=False,
        has_se_column=True,
        always_has_intervals=True,
        allowed_options=frozenset({"prior_lambda", "var_prior_lags", "training_fraction"}),
    ),
    StudyMethodContract(
        method="panel_lp",
        family="panel_lp",
        data_structure="panel",
        response_convention="y[t+h]-y[t-1]",
        estimand="panel_twfe_lp",
        allowed_identifications=("panel_twfe_exogenous", "observed_exogenous"),
        min_lags=0,
        requires_instruments=False,
        allows_controls=True,
        allows_ordering=False,
        allows_bootstrap=False,
        has_se_column=True,
        always_has_intervals=True,
        allowed_options=frozenset({"cov_type"}),
    ),
    StudyMethodContract(
        method="panel_lp_dk",
        family="panel_lp",
        data_structure="panel",
        response_convention="y[t+h]-y[t-1]",
        estimand="panel_twfe_lp",
        allowed_identifications=("panel_twfe_exogenous", "observed_exogenous"),
        min_lags=0,
        requires_instruments=False,
        allows_controls=True,
        allows_ordering=False,
        allows_bootstrap=False,
        has_se_column=True,
        always_has_intervals=True,
        allowed_options=frozenset(),
    ),
    StudyMethodContract(
        method="panel_lp_iv",
        family="panel_lp_iv",
        data_structure="panel",
        response_convention="y[t+h]-y[t-1]",
        estimand="panel_twfe_iv_lp",
        allowed_identifications=("panel_twfe_iv", "instrumental_variables"),
        min_lags=0,
        requires_instruments=True,
        allows_controls=True,
        allows_ordering=False,
        allows_bootstrap=False,
        has_se_column=True,
        always_has_intervals=True,
        allowed_options=frozenset(),
    ),
    StudyMethodContract(
        method="cce_panel_lp",
        family="panel_cce_lp",
        data_structure="panel",
        response_convention="y[t+h]-y[t-1]",
        estimand="panel_cce_lp",
        allowed_identifications=("panel_cce_factor_exogenous", "panel_twfe_exogenous", "observed_exogenous"),
        min_lags=0,
        requires_instruments=False,
        allows_controls=True,
        allows_ordering=False,
        allows_bootstrap=False,
        has_se_column=True,
        always_has_intervals=True,
        allowed_options=frozenset({"estimator", "min_obs"}),
    ),
    StudyMethodContract(
        method="lp_did",
        family="lp_did",
        data_structure="panel",
        response_convention="y[t+h]-y[t-1]",
        estimand="did_clean_controls_att",
        allowed_identifications=("staggered_did_clean_controls", "clean_controls_did"),
        min_lags=0,
        requires_instruments=False,
        allows_controls=True,
        allows_ordering=False,
        allows_bootstrap=False,
        has_se_column=True,
        always_has_intervals=True,
        allowed_options=frozenset({"weights", "clean_controls"}),
    ),
    StudyMethodContract(
        method="distributional_lp",
        family="distributional_lp",
        data_structure="time_series_or_panel",
        response_convention="y[t+h]-y[t-1]",
        estimand="distributional_adding_up_lp",
        allowed_identifications=("observed_exogenous", "panel_twfe_exogenous"),
        min_lags=0,
        requires_instruments=False,
        allows_controls=True,
        allows_ordering=False,
        allows_bootstrap=False,
        has_se_column=True,
        always_has_intervals=True,
        allowed_options=frozenset({"distribution_type", "cov_type", "enforce_adding_up", "bin_widths"}),
    ),
    StudyMethodContract(
        method="var_cholesky",
        family="svar",
        data_structure="time_series",
        response_convention="level_irf",
        estimand="svar_recursive_irf",
        allowed_identifications=("recursive",),
        min_lags=1,
        requires_instruments=False,
        allows_controls=False,
        allows_ordering=True,
        allows_bootstrap=True,
        has_se_column=False,
        always_has_intervals=False,
        allowed_options=frozenset(),
    ),
    StudyMethodContract(
        method="proxy_svar_ar",
        family="svar",
        data_structure="time_series",
        response_convention="level_irf",
        estimand="svar_proxy_irf",
        allowed_identifications=("external_instrument", "instrumental_variables"),
        min_lags=1,
        requires_instruments=True,
        allows_controls=False,
        allows_ordering=True,
        allows_bootstrap=False,
        has_se_column=True,
        always_has_intervals=True,
        allowed_options=frozenset({"hac", "bandwidth"}),
    ),
    StudyMethodContract(
        method="narrative_sign_svar",
        family="svar",
        data_structure="time_series",
        response_convention="level_irf",
        estimand="svar_narrative_sign_irf",
        allowed_identifications=("narrative_sign",),
        min_lags=1,
        requires_instruments=False,
        allows_controls=False,
        allows_ordering=True,
        allows_bootstrap=True,
        has_se_column=False,
        always_has_intervals=True,
        allowed_options=frozenset({
            "sign_restrictions",
            "narrative_restrictions",
            "n_draws",
            "n_weight_sims",
            "bayes_draws",
            "shock_index",
        }),
    ),
    StudyMethodContract(
        method="sign_zero_arrw",
        family="svar",
        data_structure="time_series",
        response_convention="level_irf",
        estimand="svar_sign_zero_irf",
        allowed_identifications=("sign_zero",),
        min_lags=1,
        requires_instruments=False,
        allows_controls=False,
        allows_ordering=True,
        allows_bootstrap=True,
        has_se_column=False,
        always_has_intervals=True,
        allowed_options=frozenset({
            "sign_restrictions",
            "zero_restrictions",
            "n_draws",
            "max_attempts",
            "prior",
            "weights",
            "shock_index",
        }),
    ),
)

STUDY_METHODS: Mapping[str, StudyMethodContract] = MappingProxyType(
    {c.method: c for c in _RAW_CONTRACTS}
)


def method_contract(method: str) -> StudyMethodContract:
    """Return the :class:`StudyMethodContract` for an allowlisted study method."""
    if not isinstance(method, str) or method not in STUDY_METHODS:
        allowed = ", ".join(STUDY_METHODS)
        raise ValueError(f"method must be one of the 14 allowlisted study methods ({allowed}); got {method!r}")
    return STUDY_METHODS[method]


def _freeze_json_value(value: Any, *, path: str) -> Any:
    """Recursively validate and freeze JSON-safe values into hashable tuples."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if type(value) is int:
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must be finite, got {value!r}")
        return float(value)
    if isinstance(value, Mapping):
        items = []
        for k in sorted(value, key=lambda x: str(x)):
            if not isinstance(k, str) or not k.strip():
                raise ValueError(f"{path} keys must be non-empty strings")
            items.append((k, _freeze_json_value(value[k], path=f"{path}.{k}")))
        return tuple(items)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json_value(v, path=f"{path}[{i}]") for i, v in enumerate(value))
    raise ValueError(f"{path} contains unsupported non-JSON value of type {type(value).__name__}")


def _thaw_json_value(value: Any) -> Any:
    """Convert frozen option tuples back into JSON-ready lists/dicts."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, tuple):
        # Distinguish frozen dict (tuple of 2-tuples (str, val) produced for mappings) vs list
        # Only decode tagged mappings when explicitly wrapped or leave dict/list conversion explicit.
        return [_thaw_json_value(v) for v in value]
    return value


def _freeze_option_tree(value: Any, *, path: str) -> Any:
    """Freeze JSON primitives/containers into hashable tagged tuples so dicts and lists stay distinct."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if type(value) is int:
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must be finite, got {value!r}")
        return float(value)
    if isinstance(value, Mapping):
        entries = []
        for k in sorted(value.keys()):
            if not isinstance(k, str) or not k.strip():
                raise ValueError(f"{path} mapping keys must be non-empty strings")
            entries.append((k, _freeze_option_tree(value[k], path=f"{path}.{k}")))
        return ("__map__", tuple(entries))
    if isinstance(value, (list, tuple)):
        if len(value) == 2 and value[0] in ("__map__", "__seq__") and isinstance(value[1], tuple):
            # Already frozen option tree node
            if value[0] == "__map__":
                return ("__map__", tuple((str(k), _freeze_option_tree(v, path=f"{path}.{k}")) for k, v in value[1]))
            return ("__seq__", tuple(_freeze_option_tree(v, path=f"{path}[{i}]") for i, v in enumerate(value[1])))
        return ("__seq__", tuple(_freeze_option_tree(v, path=f"{path}[{i}]") for i, v in enumerate(value)))
    raise ValueError(f"{path} contains unsupported option value of type {type(value).__name__}")


def thaw_options(frozen_options: tuple[tuple[str, Any], ...]) -> dict[str, Any]:
    """Convert canonical frozen ``StudySpec.options`` back to a plain JSON-safe dict."""
    def _thaw_node(node: Any) -> Any:
        if isinstance(node, tuple) and len(node) == 2 and node[0] == "__map__":
            return {str(k): _thaw_node(v) for k, v in node[1]}
        if isinstance(node, tuple) and len(node) == 2 and node[0] == "__seq__":
            return [_thaw_node(v) for v in node[1]]
        return node

    return {str(k): _thaw_node(v) for k, v in frozen_options}


def _require_int(val: Any, name: str, minimum: int = 0) -> None:
    if type(val) is not int or val < minimum:
        raise ValueError(f"options.{name} must be an integer >= {minimum}, got {val!r}")


def validate_method_options(
    method: str,
    raw_options: Mapping[str, Any] | Sequence[tuple[str, Any]] | None,
    *,
    declared_vars: Sequence[str],
    horizon: int,
) -> tuple[tuple[str, Any], ...]:
    """Validate and canonicalize ``StudySpec.options`` into a frozen sorted tuple."""
    contract = method_contract(method)
    if raw_options is None:
        return ()
    if isinstance(raw_options, Mapping):
        opt_dict = dict(raw_options)
    elif isinstance(raw_options, (list, tuple)):
        opt_dict = {}
        for item in raw_options:
            if not isinstance(item, (list, tuple)) or len(item) != 2 or not isinstance(item[0], str):
                raise ValueError("options sequence must contain (key, value) pairs with string keys")
            if item[0] in opt_dict:
                raise ValueError(f"duplicate option key: {item[0]!r}")
            opt_dict[item[0]] = item[1]
    else:
        raise ValueError("options must be a mapping or sequence of (key, value) pairs")

    frozen_pairs = tuple(
        (k, _freeze_option_tree(opt_dict[k], path=f"options.{k}"))
        for k in sorted(opt_dict.keys())
    )
    opts = thaw_options(frozen_pairs)

    unknown = sorted(set(opts) - contract.allowed_options)
    if unknown:
        raise ValueError(
            f"Unsupported option(s) {unknown} for method={method!r}; "
            f"allowed: {sorted(contract.allowed_options)}"
        )

    var_set = set(declared_vars)

    if method == "la_lp":
        if "extra_lags" in opts:
            _require_int(opts["extra_lags"], "extra_lags", 1)

    elif method == "lp_iv":
        if "weak_iv_robust" in opts and not isinstance(opts["weak_iv_robust"], bool):
            raise ValueError("options.weak_iv_robust must be a boolean")

    elif method == "bayesian_lp":
        if "prior_lambda" in opts:
            pl = opts["prior_lambda"]
            if pl != "ml" and (isinstance(pl, bool) or not isinstance(pl, (int, float)) or not math.isfinite(pl) or pl <= 0):
                raise ValueError("options.prior_lambda must be 'ml' or a positive finite float")
        if "var_prior_lags" in opts and opts["var_prior_lags"] is not None:
            _require_int(opts["var_prior_lags"], "var_prior_lags", 1)
        if "training_fraction" in opts:
            tf = opts["training_fraction"]
            if isinstance(tf, bool) or not isinstance(tf, (int, float)) or not (0.0 <= float(tf) < 1.0):
                raise ValueError("options.training_fraction must lie in [0.0, 1.0)")

    elif method == "panel_lp":
        if "cov_type" in opts and opts["cov_type"] not in ("cluster", "driscoll-kraay", "dk"):
            raise ValueError("options.cov_type must be 'cluster' or 'driscoll-kraay'")

    elif method == "cce_panel_lp":
        if "estimator" in opts and opts["estimator"] not in ("pooled", "mean_group"):
            raise ValueError("options.estimator must be 'pooled' or 'mean_group'")
        if "min_obs" in opts and opts["min_obs"] is not None:
            _require_int(opts["min_obs"], "min_obs", 2)

    elif method == "lp_did":
        if "weights" in opts and opts["weights"] not in ("equal", "vw"):
            raise ValueError("options.weights must be 'equal' or 'vw'")
        if "clean_controls" in opts and not isinstance(opts["clean_controls"], bool):
            raise ValueError("options.clean_controls must be a boolean")

    elif method == "distributional_lp":
        if "distribution_type" in opts and opts["distribution_type"] not in ("shares", "density", "quantiles"):
            raise ValueError("options.distribution_type must be 'shares', 'density', or 'quantiles'")
        if "cov_type" in opts and opts["cov_type"] not in ("hac", "driscoll_kraay"):
            raise ValueError("options.cov_type must be 'hac' or 'driscoll_kraay'")
        if "enforce_adding_up" in opts and not isinstance(opts["enforce_adding_up"], bool):
            raise ValueError("options.enforce_adding_up must be a boolean")
        if "bin_widths" in opts and opts["bin_widths"] is not None:
            bw = opts["bin_widths"]
            if not isinstance(bw, list) or not bw or any(
                isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0
                for x in bw
            ):
                raise ValueError("options.bin_widths must be a non-empty sequence of positive finite numbers")

    elif method == "proxy_svar_ar":
        if "hac" in opts and opts["hac"] not in ("newey_west", "ehw"):
            raise ValueError("options.hac must be 'newey_west' or 'ehw'")
        if "bandwidth" in opts and opts["bandwidth"] is not None:
            _require_int(opts["bandwidth"], "bandwidth", 0)

    elif method in ("narrative_sign_svar", "sign_zero_arrw"):
        if "n_draws" in opts:
            _require_int(opts["n_draws"], "n_draws", 2)
        if "shock_index" in opts:
            _require_int(opts["shock_index"], "shock_index", 0)
        if "sign_restrictions" in opts:
            sr = opts["sign_restrictions"]
            if not isinstance(sr, list):
                raise ValueError("options.sign_restrictions must be a list of restriction objects")
            for idx_r, item in enumerate(sr):
                if not isinstance(item, dict) or not {"variable", "sign"} <= set(item):
                    raise ValueError(f"options.sign_restrictions[{idx_r}] requires 'variable' and 'sign'")
                if item["variable"] not in var_set:
                    raise ValueError(f"options.sign_restrictions[{idx_r}].variable {item['variable']!r} not in declared variables")
                if item["sign"] not in (-1, 1):
                    raise ValueError(f"options.sign_restrictions[{idx_r}].sign must be -1 or +1")
                h_r = item.get("horizon", 0)
                if type(h_r) is not int or not (0 <= h_r <= horizon):
                    raise ValueError(f"options.sign_restrictions[{idx_r}].horizon must be an int in [0, {horizon}]")
                sh_r = item.get("shock", 0)
                if type(sh_r) is not int or sh_r < 0:
                    raise ValueError(f"options.sign_restrictions[{idx_r}].shock must be an int >= 0")

        if method == "narrative_sign_svar":
            if "n_weight_sims" in opts:
                _require_int(opts["n_weight_sims"], "n_weight_sims", 10)
            if "bayes_draws" in opts and not isinstance(opts["bayes_draws"], bool):
                raise ValueError("options.bayes_draws must be a boolean")
            if "narrative_restrictions" in opts:
                nr = opts["narrative_restrictions"]
                if not isinstance(nr, list):
                    raise ValueError("options.narrative_restrictions must be a list of restriction objects")
                for idx_r, item in enumerate(nr):
                    if not isinstance(item, dict) or not {"kind", "date"} <= set(item):
                        raise ValueError(f"options.narrative_restrictions[{idx_r}] requires 'kind' and 'date'")
                    if item["kind"] not in ("shock_sign", "hd_dominance", "shock_bound"):
                        raise ValueError(f"options.narrative_restrictions[{idx_r}].kind invalid: {item['kind']!r}")
                    if not isinstance(item["date"], (str, int)) or isinstance(item["date"], bool):
                        raise ValueError(f"options.narrative_restrictions[{idx_r}].date must be ISO date string or row index")
                    if "variable" in item and item["variable"] is not None and isinstance(item["variable"], str):
                        if item["variable"] not in var_set:
                            raise ValueError(f"options.narrative_restrictions[{idx_r}].variable {item['variable']!r} not in declared variables")

        if method == "sign_zero_arrw":
            if "max_attempts" in opts and opts["max_attempts"] is not None:
                _require_int(opts["max_attempts"], "max_attempts", 10)
            if "prior" in opts and opts["prior"] not in ("flat_niw", "minnesota"):
                raise ValueError("options.prior must be 'flat_niw' or 'minnesota'")
            if "weights" in opts and opts["weights"] not in ("importance", "unweighted"):
                raise ValueError("options.weights must be 'importance' or 'unweighted'")
            if "zero_restrictions" in opts:
                zr = opts["zero_restrictions"]
                if not isinstance(zr, list):
                    raise ValueError("options.zero_restrictions must be a list of restriction objects")
                for idx_r, item in enumerate(zr):
                    if not isinstance(item, dict) or "variable" not in item:
                        raise ValueError(f"options.zero_restrictions[{idx_r}] requires 'variable'")
                    if item["variable"] not in var_set:
                        raise ValueError(f"options.zero_restrictions[{idx_r}].variable {item['variable']!r} not in declared variables")
                    h_r = item.get("horizon", 0)
                    if type(h_r) is not int or not (0 <= h_r <= horizon):
                        raise ValueError(f"options.zero_restrictions[{idx_r}].horizon must be an int in [0, {horizon}]")
                    sh_r = item.get("shock", 0)
                    if type(sh_r) is not int or sh_r < 0:
                        raise ValueError(f"options.zero_restrictions[{idx_r}].shock must be an int >= 0")

    return frozen_pairs


def spec_to_dict(spec: StudySpec) -> dict[str, Any]:
    """Serialize a :class:`StudySpec` into a canonical JSON-ready dictionary."""
    return {
        "name": spec.name,
        "method": spec.method,
        "variables": [
            {
                "name": v.name,
                "unit": v.unit,
                "transform": v.transform,
                "scale": v.scale,
            }
            for v in spec.variables
        ],
        "responses": list(spec.responses),
        "shock": spec.shock,
        "frequency": spec.frequency,
        "identification": spec.identification,
        "lags": spec.lags,
        "horizon": spec.horizon,
        "shock_size": spec.shock_size,
        "controls": list(spec.controls),
        "ordering": list(spec.ordering),
        "sample_start": spec.sample_start,
        "sample_end": spec.sample_end,
        "ci": spec.ci,
        "seed": spec.seed,
        "n_boot": spec.n_boot,
        "instruments": list(spec.instruments),
        "entity_col": spec.entity_col,
        "time_col": spec.time_col,
        "options": thaw_options(spec.options),
    }


def spec_from_dict(payload: Mapping[str, Any]) -> StudySpec:
    """Reconstruct and validate a :class:`StudySpec` from a dictionary."""
    from ._core import StudySpec, VariableSpec

    if not isinstance(payload, Mapping):
        raise ValueError(f"StudySpec payload must be a mapping, got {type(payload).__name__}")
    allowed_keys = {
        "name", "method", "variables", "responses", "shock", "frequency",
        "identification", "lags", "horizon", "shock_size", "controls",
        "ordering", "sample_start", "sample_end", "ci", "seed", "n_boot",
        "instruments", "entity_col", "time_col", "options",
    }
    unknown = sorted(set(payload.keys()) - allowed_keys)
    if unknown:
        raise ValueError(f"Unknown StudySpec field(s): {unknown}")
    if "variables" not in payload or not isinstance(payload["variables"], (list, tuple)):
        raise ValueError("StudySpec payload requires a 'variables' list")

    vars_parsed = []
    for i, item in enumerate(payload["variables"]):
        if isinstance(item, VariableSpec):
            vars_parsed.append(item)
        elif isinstance(item, Mapping):
            unknown_v = sorted(set(item.keys()) - {"name", "unit", "transform", "scale"})
            if unknown_v:
                raise ValueError(f"variables[{i}] has unknown field(s): {unknown_v}")
            vars_parsed.append(VariableSpec(**item))
        else:
            raise ValueError(f"variables[{i}] must be a mapping or VariableSpec")

    kwargs = dict(payload)
    kwargs["variables"] = tuple(vars_parsed)
    for seq_key in ("responses", "controls", "ordering", "instruments"):
        if seq_key in kwargs and isinstance(kwargs[seq_key], list):
            kwargs[seq_key] = tuple(kwargs[seq_key])
    return StudySpec(**kwargs)


def _no_dupes_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key in StudySpec: {k}")
        out[k] = v
    return out


def _no_nonfinite(token: str) -> None:
    raise ValueError(f"nonfinite JSON constant in StudySpec: {token}")


def spec_to_json(spec: StudySpec, *, indent: int | None = None) -> str:
    """Serialize :class:`StudySpec` to strict RFC 8259 JSON (`allow_nan=False`)."""
    data = spec_to_dict(spec)
    if indent is None:
        return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=indent)


def spec_from_json(source: str | bytes | Path) -> StudySpec:
    """Deserialize and validate a :class:`StudySpec` from JSON text, bytes, or file path."""
    if isinstance(source, Path):
        text = source.read_text(encoding="utf-8")
    elif isinstance(source, bytes):
        text = source.decode("utf-8")
    elif isinstance(source, str):
        text = source
    else:
        raise TypeError(f"spec_from_json expects str, bytes, or Path, got {type(source).__name__}")
    parsed = json.loads(
        text,
        object_pairs_hook=_no_dupes_pairs,
        parse_constant=_no_nonfinite,
    )
    return spec_from_dict(parsed)
