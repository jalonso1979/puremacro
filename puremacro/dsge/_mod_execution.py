"""Validated source-ordered adapter over the existing numerical methods."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
import hashlib
import inspect
import json
from typing import Any
from pathlib import Path

import numpy as np
import pandas as pd

from ._results import DynareCommandInvocation, DynareCommandResults
from .inspection import ModInspectionReport, _ORDERED_OPTIONS, _data_schema_error, inspect_mod


class ModCompatibilityError(ValueError):
    """An incompatible command program, detected before numerical execution."""

    def __init__(self, report: ModInspectionReport):
        self.report = report
        super().__init__(report.summary())


class ModExecutionError(RuntimeError):
    """A numerical command failed; ``results`` retains completed and failed entries."""

    def __init__(self, message: str, results: DynareCommandResults,
                 report: ModInspectionReport):
        self.results = results
        self.report = report
        super().__init__(message)


def _require_supported(
    report: ModInspectionReport,
    *,
    loading: bool = False,
    allow_unsupported_scripts: bool = False,
) -> None:
    allowed = {"DATA_REQUIRED"} if loading else set()
    if allow_unsupported_scripts:
        allowed |= {"HOST_SCRIPT", "UNSUPPORTED_STATEMENT", "PAC_SCRIPT", "COMMITMENT_TAIL"}
    bad = [
        issue
        for issue in report.issues
        if issue.status != "info" and issue.code not in allowed
    ]
    if report.coverage != "complete" or bad:
        raise ModCompatibilityError(report)


def execute_mod(
    source: str | Path,
    *,
    params: Mapping[str, float] | None = None,
    defines: Mapping[str, int | float | bool] | None = None,
    data: Any = None,
    sigma: Any = None,
    ordered: bool = False,
    allow_unsupported_scripts: bool = False,
    base_dir: str | Path | None = None,
) -> Any:
    """Execute a ``.mod`` program 100% natively in Python (Contract C1).

    Supports ``data`` as ``None``, ``str``, ``Path``, ``pd.DataFrame``,
    ``Mapping[str, pd.DataFrame]``, or ``ObservationBinding``.
    """
    norm_data = Path(data) if isinstance(data, str) else data
    if not ordered:
        from ._mod_text import _preprocess_with_provenance
        from .dynare import load_mod
        from .inspection import _read_source

        loaded: Any
        if defines:
            raw_txt, src_lbl, src_dir = _read_source(source)
            eff_dir = Path(base_dir).resolve() if base_dir is not None else src_dir
            expanded_txt, _ = _preprocess_with_provenance(
                raw_txt, source=src_lbl, base_dir=eff_dir, defines=defines
            )
            loaded = load_mod(expanded_txt, params=params)
        else:
            loaded = load_mod(source, params=params)
        return loaded.execute_mod_commands(data=norm_data, sigma=sigma, ordered=False)

    report = inspect_mod(
        source,
        ordered=True,
        data=norm_data,
        base_dir=base_dir,
        defines=defines,
    )
    from ..dynamic import _kind

    expanded_src = getattr(report, "_expanded_source", "")
    if _kind(expanded_src) == "occbin":
        from .occbin_mod import read_occbin_mod

        occ_spec: Any = read_occbin_mod(source, params=params, defines=defines)
        return occ_spec.solve(data=norm_data) if "data" in inspect.signature(occ_spec.solve).parameters else occ_spec.solve()

    if report.entry_point == "commitment":
        from ._commitment import run_commitment

        return run_commitment(
            report,
            data=norm_data,
            params=params,
            sigma=sigma,
            theoretical_only=allow_unsupported_scripts,
        )
    if report.entry_point == "pac":
        from ._pac import run_pac

        return run_pac(source, data=norm_data, params=params, defines=defines, sigma=sigma)
    if report.entry_point == "heterogeneity":
        from ._heterogeneity import run_heterogeneity

        return run_heterogeneity(report, data=norm_data, params=params, sigma=sigma)

    _require_supported(report, allow_unsupported_scripts=allow_unsupported_scripts)
    from .model import read_mod

    spec = read_mod(source, params=params, base_dir=base_dir, defines=defines)
    if allow_unsupported_scripts and getattr(spec, "_ordered_inspection", None) is not None:
        insp = spec._ordered_inspection
        cleaned = replace(
            insp,
            issues=tuple(
                i for i in insp.issues
                if i.code not in {"HOST_SCRIPT", "UNSUPPORTED_STATEMENT"}
            ),
        )
        for attr in ("_expanded_source", "_model_symbols", "_varobs", "_report_plan", "_steady_file", "_irf_targets"):
            if hasattr(insp, attr):
                object.__setattr__(cleaned, attr, getattr(insp, attr))
        spec = replace(spec, _ordered_inspection=cleaned)
    return _execute_ordered(spec, norm_data, sigma)


def _selected_result(result: Any, names: tuple[str, ...], command: str,
                     *, irf_count: int | None = None) -> Any:
    # Python's full result includes horizon h. Dynare displays h observations
    # beginning with the impact. Preserve the full result for Python callers.
    if command == "stoch_simul" and irf_count is not None:
        responses = {key: series.iloc[:int(irf_count)].copy()
                     for key, series in result.irfs.items()} if irf_count else {}
        result = replace(result, irfs=responses)
    if not names:
        return result
    selection = list(names)
    if command == "stoch_simul":
        moments = result.theoretical_moments
        if moments is not None:
            moments = replace(moments,
                moments=moments.moments.loc[selection].copy(),
                covariance=moments.covariance.loc[selection, selection].copy(),
                correlation=(moments.correlation.loc[selection, selection].copy()
                             if moments.correlation is not None else None),
                autocorr=moments.autocorr.loc[selection].copy(),
                fevd=moments.fevd.loc[selection].copy(),
                autocorr_matrices=[x.loc[selection, selection].copy() for x in moments.autocorr_matrices])
        return replace(result, variable_names=names, theoretical_moments=moments,
            simulated_moments=(result.simulated_moments.loc[selection].copy()
                               if result.simulated_moments is not None else None),
            irfs={f"{v}_{s}": result.irfs[f"{v}_{s}"].copy() for v in names for s in result.shock_names
                  if f"{v}_{s}" in result.irfs},
            _sim_corr=(result._sim_corr.loc[selection, selection].copy() if result._sim_corr is not None else None))
    if command == "estimation":
        # Output lists select endogenous paths only. All observed series enter
        # the likelihood. Structural shocks and measurement errors keep labels.
        updates = {}
        for key in ("updated_variables", "filtered_variables", "smoothed_variables",
                    "forecast_mean", "forecast_std", "forecast_std_me"):
            table = getattr(result, key)
            if not table.empty:
                updates[key] = table.loc[:, [v for v in selection if v in table]].copy()
        return replace(result, **updates)
    if command == "shock_decomposition":
        return replace(result, variable_names=selection,
                       components={v: result.components[v].copy() for v in names})
    # Smoother output keeps the full state system and fitted observable system;
    # output selections only narrow the presentation frames that contain them.
    return replace(result,
        states=result.states.loc[:, [v for v in names if v in result.states]].copy(),
        filtered_states=result.filtered_states.loc[:, [v for v in names if v in result.filtered_states]].copy(),
        smoothed_obs=result.smoothed_obs.loc[:, [v for v in names if v in result.smoothed_obs]].copy(),
        varobs=tuple(v for v in names if v in result.smoothed_obs))


def _fingerprint(model: Any, data: Any, sigma: Any, report: ModInspectionReport) -> str:
    payload = dict(params=dict(model._params), variables=list(model.variables),
                   shocks=list(model.shocks), sources=report.source_hashes, sigma=sigma,
                   covariance=np.asarray(model._shock_cov).tolist() if model._shock_cov is not None else None)
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, default=float).encode())
    if data is not None:
        digest.update(pd.util.hash_pandas_object(data, index=True).to_numpy().tobytes())
        digest.update(json.dumps([str(x) for x in data.columns]).encode())
    return digest.hexdigest()


def _execute_ordered(model: Any, data: pd.DataFrame | Path | None, sigma: Any) -> DynareCommandResults:
    from ._binding import ObservationBinding
    result = _execute_core(model, data, sigma)
    if isinstance(data, ObservationBinding) and result.estimation is not None:
        result.estimation.metadata["binding"] = data.metadata
    inspection = getattr(model, "_ordered_inspection", None)
    plan = getattr(inspection, "_report_plan", None)
    if plan is None or inspection is None:
        return result
    if result.stoch_simul is None:
        raise ValueError("Report requires a completed stoch_simul")
    location = inspection.statements[-1].location
    options = dict(index=len(result.invocations), command="report", source=location,
                   requested_variables=(), explicit_options={}, effective_options={"format": "pdf"},
                   input_fingerprint=result.invocations[-1].input_fingerprint)
    try:
        rendered = plan.render(result.stoch_simul.irfs)
    except Exception as exc:
        failed = DynareCommandInvocation(**options, status="failed", error=str(exc))
        raise ModExecutionError(f"{location.source}:{location.line}: report failed: {exc}",
            replace(result, invocations=(*result.invocations, failed)), inspection) from exc
    invocation = DynareCommandInvocation(**options, status="success", result=rendered,
                                         selected_result=rendered)
    return replace(result, report=rendered, invocations=(*result.invocations, invocation),
                   commands_executed=(*result.commands_executed, "report"))


def _execute_core(model: Any, data: Any, sigma: Any) -> DynareCommandResults:
    if isinstance(data, str):
        data = Path(data)
    source = getattr(model, "_mod_source_text", None)
    if source is None:
        raise ValueError("Ordered execution requires a model returned by load_mod, with source provenance.")
    # Use the immutable expanded snapshot captured at load time: included files
    # may have changed since loading, and must never silently change this study.
    report = getattr(model, "_ordered_inspection", None)
    if report is None:
        if "@#" in source or "@{" in source:
            raise ValueError("Macro programs require load_mod(command_mode='ordered') to retain inspection provenance before solving")
        report = inspect_mod(source, ordered=True, data=data,
                             base_dir=getattr(model, "_mod_base_dir", None))
    from ._binding import ObservationBinding
    matching = getattr(report, "_irf_targets", None)
    if data is not None and matching:
        _require_supported(report, loading=True)
        if not isinstance(data, Path):
            raise ValueError("pass a data directory for IRF importdata declarations")
        program, hashes = matching.bind(data, Path(getattr(model, "_mod_base_dir", None) or Path.cwd()))
        expanded = getattr(report, "_expanded_source")
        report = replace(report, source_hashes={**report.source_hashes, **hashes},
                         issues=tuple(i for i in report.issues if i.code != "DATA_REQUIRED"))
        object.__setattr__(report, "_expanded_source", expanded)
        object.__setattr__(report, "_irf_targets", program)
        data = None
    elif isinstance(data, (Path, ObservationBinding)):
        from ._ordered_datafile import _read_estimation_data

        _require_supported(report, loading=True)
        if isinstance(data, ObservationBinding):
            named = [s for s in report.statements if s.name == "estimation" and s.category == "command"]
            hashes = {"observations:" + data.name: data.sha256}
            data = data.resolve(named, model._dag.varobs)
        elif data.is_file():
            est_stmt = next((s for s in report.statements if s.name in {"estimation", "calib_smoother"} and s.category == "command"), None)
            s_opts = dict(est_stmt.effective_options) if est_stmt is not None else {}
            data, src_str = _read_estimation_data(
                s_opts,
                mod_path=Path(getattr(model, "_mod_base_dir", None) or Path.cwd()) / "model.mod",
                data=data,
                varobs=model._dag.varobs,
            )
            hashes = {str(src_str): hashlib.sha256(Path(src_str).read_bytes()).hexdigest()} if Path(str(src_str)).is_file() else {}
        else:
            data, hashes = _read_estimation_data(
                data, Path(getattr(model, "_mod_base_dir", None) or Path.cwd()),
                report.statements, model._dag.varobs,
            )
        expanded = getattr(report, "_expanded_source")
        report = replace(report, source_hashes={**report.source_hashes, **hashes})
        object.__setattr__(report, "_expanded_source", expanded)
    elif isinstance(data, Mapping) and not isinstance(data, pd.DataFrame):
        from ._ordered_datafile import _read_estimation_data

        _require_supported(report, loading=True)
        est_stmts = [s for s in report.statements if s.name in {"estimation", "calib_smoother"} and s.category == "command"]
        if len(est_stmts) == 1:
            data, src_tag = _read_estimation_data(
                est_stmts[0].effective_options,
                mod_path=Path(getattr(model, "_mod_base_dir", None) or Path.cwd()) / "model.mod",
                data=data,
                varobs=model._dag.varobs,
            )
            expanded = getattr(report, "_expanded_source")
            report = replace(report, source_hashes={**report.source_hashes, str(src_tag): str(src_tag).split(":")[-1]})
            object.__setattr__(report, "_expanded_source", expanded)
    # Retain the expanded source when resolving a cached data requirement.
    # Both runners validate the actual observations before any command.
    if data is not None and any(i.code == "DATA_REQUIRED" for i in report.issues):
        expanded = getattr(report, "_expanded_source")
        report = replace(report, issues=tuple(i for i in report.issues if i.code != "DATA_REQUIRED"))
        object.__setattr__(report, "_expanded_source", expanded)
    _require_supported(report)
    from .model import NonlinearModel
    from .inspection import _OUTPUT_COMMANDS, _PF_COMMANDS, _STATIC_COMMANDS
    policy = next((s for s in report.statements
                   if s.category == "command" and s.name in {"ramsey_model", "osr"}), None)
    if policy and sigma is not None:
        raise ValueError("Policy studies require the covariance declared in shocks.")
    if policy and policy.name == "ramsey_model":
        if isinstance(model, NonlinearModel):
            model = model.solve()
        elif not hasattr(model, "_ramsey_result") or getattr(model, "_ordered_inspection", None) is None:
            raise ValueError("Reload the Ramsey program with command_mode='ordered'.")
    needs_deterministic = any(
        s.category == "command"
        and (
            s.name in _PF_COMMANDS | _STATIC_COMMANDS | _OUTPUT_COMMANDS | {"method_of_moments", "osr", "set_param_value"}
            or (s.name == "stoch_simul" and s.effective_options.get("qz_criterium") is not None)
        )
        for s in report.statements
    )
    if isinstance(model, NonlinearModel) or needs_deterministic:
        from ._deterministic_execution import _execute_deterministic
        return _execute_deterministic(model, data, sigma, report)
    commands = [s for s in report.statements if s.name in _ORDERED_OPTIONS and s.category == "command"]
    # Validate all data and effective options before the first numerical call.
    planned = []
    for statement in commands:
        opts = dict(statement.effective_options)
        for key in ("order", "irf", "periods", "ar", "drop", "first_obs", "nobs"):
            if key in opts and opts[key] is not None:
                value = opts[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) != value:
                    raise ValueError(f"{statement.location.source}:{statement.location.line}: {key} must be an integer")
                if value < (1 if key in {"order", "first_obs", "nobs"} else 0):
                    raise ValueError(f"{key} is outside the supported range")
        if statement.name == "stoch_simul" and opts["order"] not in {1, 2, 3}:
            raise ValueError("Ordered stoch_simul supports order 1, 2, or 3")
        frame = None
        if statement.name == "estimation":
            from ._ordered_estimation import _sample

            if sigma is not None:
                raise ValueError("estimation takes shock variances from shocks and estimated_params, not sigma=")
            frame = _sample(data, model._varobs, opts)
        elif statement.name in {"calib_smoother", "shock_decomposition"}:
            if not isinstance(data, pd.DataFrame):
                raise ValueError(f"{statement.name} requires data DataFrame")
            required = list(getattr(model, "_varobs", None) or [])
            schema_error = _data_schema_error(data, list(model.variables), required)
            if schema_error:
                raise ValueError(schema_error)
            start = int(opts["first_obs"]) - 1
            stop = None if opts["nobs"] is None else start + int(opts["nobs"])
            frame = data.iloc[start:stop]
            if frame.empty or (stop is not None and stop > len(data)):
                raise ValueError("Requested first_obs/nobs sample lies outside supplied data")
            if statement.name == "calib_smoother" and statement.variables:
                available = set(model.states) | set(required or data.columns)
                absent = set(statement.variables) - available
                if absent:
                    raise ValueError(f"Smoother cannot report non-state, non-observable variables: {sorted(absent)}")
        planned.append((statement, opts, frame))

    # Hash every command input before execution, so even a malformed index or
    # unhashable data value cannot fail after an earlier numerical command.
    fingerprints = [_fingerprint(model, frame, sigma, report) for _, _, frame in planned]
    invocations: list[DynareCommandInvocation] = []
    aliases: dict[str, Any] = {}
    attr = {"ramsey_model": "ramsey", "stoch_simul": "stoch_simul", "calib_smoother": "smoother",
            "shock_decomposition": "shock_decomposition", "estimation": "estimation"}

    def results() -> DynareCommandResults:
        return DynareCommandResults(**aliases,
            commands_executed=tuple(i.command for i in invocations if i.status == "success"),
            invocations=tuple(invocations))

    for (statement, opts, frame), fingerprint in zip(planned, fingerprints):
        common: dict[str, Any] = dict(index=len(invocations), command=statement.name, source=statement.location,
            requested_variables=statement.variables, explicit_options=deepcopy(statement.options),
            effective_options=deepcopy(opts), input_fingerprint=fingerprint)
        try:
            if statement.name == "ramsey_model":
                result = model._ramsey_result
                common["effective_options"]["planner_discount"] = result.planner_discount
            elif (statement.name == "stoch_simul" and opts["order"] == 1
                  and opts["periods"] == 0 and opts["hp_filter"] is None):
                from ._ordered_unit_roots import ordered_solved_first_order
                from ._static_commands import transform_loglinear_model

                sim_model = (
                    transform_loglinear_model(model, requested_variables=statement.variables)
                    if opts.get("loglinear")
                    else model
                )
                result = ordered_solved_first_order(sim_model, opts, sigma, variables=statement.variables)
            elif statement.name == "stoch_simul":
                from ._static_commands import transform_loglinear_model

                sim_model = (
                    transform_loglinear_model(model, requested_variables=statement.variables)
                    if opts.get("loglinear")
                    else model
                )
                stoch_kw: dict[str, Any] = dict(
                    order=int(opts["order"]),
                    irf=int(opts["irf"]),
                    periods=int(opts["periods"]),
                    ar=int(opts["ar"]),
                    burn=int(opts["drop"]),
                    hp_filter=opts["hp_filter"],
                    pruning=opts["pruning"],
                    sigma=sigma,
                )
                if "seed" in opts and opts["seed"] is not None:
                    stoch_kw["seed"] = int(opts["seed"])
                if int(opts["periods"]) > 0 and int(opts["order"]) == 1 and int(opts.get("simul_replic") or 0) > 0:
                    stoch_kw["simul_replic"] = int(opts["simul_replic"])
                result = sim_model.stoch_simul(**stoch_kw)
                result = result._with_irf_display(opts, sim_model, sigma, statement.variables)
            elif statement.name == "estimation":
                from ._ordered_estimation import _estimate

                est_sig = inspect.signature(_estimate)
                if "statements" in est_sig.parameters:
                    result = _estimate(
                        model._dag,
                        (statement,),
                        path=Path(getattr(model, "_mod_base_dir", None) or Path.cwd()) / "model.mod",
                        data=frame if frame is not None else data,
                        defines=report.defines,
                        option_state=opts,
                    )
                else:
                    result = _estimate(model, frame, opts, report.source_hashes, fingerprint)
            elif statement.name == "calib_smoother":
                covariance = model._shock_covariance(sigma) if sigma is not None else None
                result = model.smoother(frame, prefilter=bool(opts["prefilter"]), shock_cov=covariance)
            else:
                result = model.shock_decomposition(frame, sigma=sigma)
            result = deepcopy(result)
            selected = _selected_result(result, statement.variables, statement.name, irf_count=opts.get("irf"))
            invocations.append(DynareCommandInvocation(**common, status="success", result=result,
                                                       selected_result=selected))
            aliases[attr[statement.name]] = result
        except Exception as exc:
            invocations.append(DynareCommandInvocation(**common, status="failed", error=f"{type(exc).__name__}: {exc}"))
            raise ModExecutionError(
                f"{statement.location.source}:{statement.location.line}: {statement.name} failed: {exc}",
                results(), report) from exc
    return results()
