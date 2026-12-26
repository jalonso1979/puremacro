"""Explicit structural-only solutions for programs that request samples or scripts."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .inspection import _line_offsets, inspect_mod


@dataclass(frozen=True)
class TheoreticalStudy:
    """A structural solution with every departure from command replay identified."""
    route: str
    solution: Any
    irfs: dict[str, Any]
    source_hashes: dict[str, str]
    omissions: tuple[str, ...]
    requested_periods: int | None = None
    results: Any = None
    requested_order: int | None = None
    order: int | None = None
    moments: Any = None


def theoretical(
    path: Path, *, params: Mapping[str, float] | None,
    defines: Mapping[str, int | float | bool] | None, data: Path | None,
    order: int | None = None, refine_steady_state: bool = False,
) -> TheoreticalStudy:
    """Never execute command scripts, generate observations or fit a generated sample."""
    report = inspect_mod(path, ordered=True, defines=defines)
    if order is not None and (type(order) is not int or order not in (1, 2, 3)):
        raise ValueError("Expected order=1, 2 or 3")
    if order is not None and report.entry_point in {"heterogeneity", "pac", "commitment"}:
        raise ValueError("An order override requires an ordinary stoch_simul model")
    if refine_steady_state and report.entry_point != "heterogeneity":
        raise ValueError("refine_steady_state requires a heterogeneous model")
    if report.entry_point == "heterogeneity":
        from ._heterogeneity import run_heterogeneity
        if data is not None:
            report = inspect_mod(path, ordered=True, defines=defines, data=data)
        study = run_heterogeneity(report, data=data, params=params, sigma=None, theoretical_only=True,
                                  refine_steady_state=refine_steady_state)
        periods = next((s.effective_options.get("periods", 0) for s in report.statements
                        if s.name == "heterogeneity_simulate"), 0)
        return TheoreticalStudy("heterogeneity", study.solution, study.simulation.irfs if study.simulation else {},
                                report.source_hashes, tuple(study.omissions), periods, study)
    if data is not None:
        raise ValueError("Only a declared household steady state can use data= in a theoretical study")
    if report.entry_point == "commitment":
        from ._commitment import commitment_study
        return commitment_study(report, params=params)
    if report.entry_point == "pac":
        from ._pac import read_pac
        pac = read_pac(path, params=params, defines=defines)
        pac_omitted = tuple(pac.inspection.suggestions()) + ("Structural PAC weights only. No estimation.",)
        return TheoreticalStudy("pac", pac, {}, pac.inspection.source_hashes, pac_omitted)
    source = getattr(report, "_expanded_source", "")
    from ._parser import Tokenizer
    tokens = Tokenizer(source, strict=False).tokenize()
    first_policy = next((t.value for i, t in enumerate(tokens)
                         if t.value in ("ramsey_model", "stoch_simul")
                         and (not i or tokens[i-1].type == "SEMI")
                         and tokens[i+1].type in ("LPAREN", "SEMI", "IDENT")), None)
    if first_policy == "ramsey_model":
        if order is not None:
            raise ValueError("An order override requires an ordinary stoch_simul model")
        from ._commitment import read_commitment
        policy = read_commitment(path, params=params, defines=defines)
        return TheoreticalStudy("ramsey", policy, policy.irfs, policy.source_hashes, (
            "First-order commitment solution only. Sample, postprocessing and estimation omitted.",
        ), policy.requested_periods)
    sidecar = getattr(report, "_steady_file", None)
    if sidecar and report.coverage != "complete":
        raise ValueError(report.summary())
    command = next((s for s in report.statements
                    if s.category == "command" and s.name == "stoch_simul"), None)
    if command is None:
        raise ValueError("Expected a structural model followed by stoch_simul, a PAC or a household study")
    if any(issue.code == "HOST_SCRIPT" and issue.statement_index is not None
           and issue.statement_index < command.index for issue in report.issues):
        from ._mod_execution import ModCompatibilityError
        raise ModCompatibilityError(report)
    loc = command.location
    stop = _line_offsets(source)[loc.expanded_end_line - 1] + loc.expanded_end_column - 1
    prefix = source[:stop]
    # Reinspect the prefix, so a later script cannot suppress an earlier diagnostic.
    from .model import _read_inspected
    source_dir = path.resolve().parent
    program = inspect_mod(prefix, ordered=True, base_dir=source_dir)
    if sidecar:
        # An in-memory prefix has no adjacent files of its own. Carry over
        # exactly the sources checked against the original file.
        object.__setattr__(program, "_steady_file", sidecar)
        for name, digest in report.source_hashes.items():
            if name in program.source_hashes and program.source_hashes[name] != digest:
                raise ValueError("Source changed during structural inspection")
            program.source_hashes[name] = digest
    commands = [s for s in program.statements if s.category == "command"]
    if program.exit_code or not commands or commands[-1].name != "stoch_simul":
        raise ValueError(program.summary())
    if any(s.name not in {"steady", "resid", "check"} for s in commands[:-1]):
        raise ValueError("Only steady, resid and check can precede a structural stoch_simul")
    if any(s.index > commands[0].index and s.category == "calibration assignment"
           for s in program.statements):
        raise ValueError("Structural extraction requires a fixed calibration before the first command")
    spec = _read_inspected(program, source_dir, params)
    opts = commands[-1].effective_options
    horizon = opts["irf"] or 40
    if not isinstance(horizon, int) or not 1 <= horizon <= 10000:
        raise ValueError("Expected an IRF horizon from 1 through 10000")
    omitted = ["No generated sample or command replay. Any reported moments are analytical."]
    requested = opts["order"]
    applied = order if order is not None else requested
    if spec._dag.is_linear and applied > 1:
        applied = 1
        omitted.append("model(linear) uses the first-order rule.")
    if applied != requested:
        omitted.append(f"Requested perturbation order {requested} replaced with order {applied}.")
    if applied > 1:
        omitted.append("Higher-order responses use a single impulse against a zero-shock pruned path.")
    if not opts["irf"]:
        omitted.append("irf=0 replaced with a 40-period response.")
    if source[stop:].strip() or any(s.category == "report" for s in report.statements):
        omitted.append(f"All text after stoch_simul at {loc.source}:{loc.line} omitted.")
    if spec._dag.is_linear and spec.steady_state is None and spec.guess is None:
        # Homogeneous deviation models may have an unidentified nominal level.
        # build_dynare verifies all static residuals at the supplied normalization.
        from .build import SteadyStateError
        try:
            solved = spec.solve(steady_state=dict.fromkeys(spec.variables, 0.0))
        except SteadyStateError:
            # An affine linear model can have a nonzero intercept. Find the
            # equilibrium from the default guess and verify it as usual.
            solved = spec.solve(order=1)
    else:
        solved = spec.solve(order=applied)
    from ._reporting import check_irf_names
    linear = solved if applied == 1 else solved.first_order
    check_irf_names(linear.variables, linear.shocks)
    factor = linear._ordered_impulses(None)
    responses = {}
    for j, shock in enumerate(linear.shocks):
        if applied == 1:
            frame = linear._impulse_frame(horizon - 1, factor[:, j])
        else:
            frame = solved._impulse_path(factor[:, j], horizon - 1, 1.0 if applied == 3 else 0.0, None)
        if not np.isfinite(frame.to_numpy()).all():
            raise ValueError(f"Non-finite response to {shock}")
        for variable in commands[-1].variables or linear.variables:
            responses[f"{variable}_{shock}"] = frame[variable]
    moments = None
    radius = np.max(np.abs(np.linalg.eigvals(linear.solution.G)), initial=0.0)
    if radius >= 1 - 1e-10:
        omitted.append("Full-system unconditional moments withheld for a nonstationary or near-unit root.")
    elif applied > 1 and opts["hp_filter"] is not None:
        omitted.append("Higher-order HP-filtered moments are unavailable.")
    elif applied == 3 and not opts["pruning"]:
        omitted.append("Third-order moments require pruning.")
    else:
        kwargs: dict[str, Any] = {}
        if applied == 1:
            kwargs["hp_filter"] = opts["hp_filter"]
        elif applied == 2:
            kwargs["pruning"] = bool(opts["pruning"])
        moments = solved.theoretical_moments(lags=opts["ar"], **kwargs)
    hashes = {**report.source_hashes, **{name: digest for name, digest in spec.source_hashes.items()
                                      if name != "<text>"}}
    return TheoreticalStudy("stoch_simul", solved, responses, hashes, tuple(omitted), opts["periods"],
                            requested_order=requested, order=applied, moments=moments)
