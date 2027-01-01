"""File-oriented entry point for dynamic models. Import solver families lazily."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Mapping, Sequence

if TYPE_CHECKING:
    from .core import EquilibriumLinearization
    from .dsge.inspection import ModInspectionReport

from ._quality import QualityReport, record


def load(
    path: str | Path,
    *,
    params: Mapping[str, Any] | None = None,
    companion: str | Path | None = None,
    kind: str = "auto",
    defines: Mapping[str, int | float | bool] | None = None,
) -> DynamicModel:
    """Read a PureMacro DP, HA, OLG or Dynare file.

    For one-asset economies declaring targets, loading also calibrates
    the initial stationary economy. Inspect spec.calibration for the fit.
    Commands such as solve, transition and estimation are not executed.

    Use a .pm recursive companion or a .mod source with a matching .pm for
    local/global comparisons. A standalone Dynare model supports local solves.
    The direct submodule readers also accept source strings. This convenience
    interface takes a file path. Reload after editing the source, a Dynare
    include or its companion, or to change the fixed parameter overrides.
    Use defines={"CASE": 1} for numeric Dynare macro switches (-DCASE=1).
    Supply kind='dynare', 'occbin', 'dp', 'economy', 'two_asset_economy', 'lifecycle', 'pension_ge', 'olg', 'risk_ha' or 'ha' to override detection.
    """
    return DynamicModel(path, params=params, companion=companion, kind=kind, defines=defines)


class _Dynare:
    """Run supported .mod programs with pm.dynare(path), or check pm.dynare.inspect(path)."""

    @staticmethod
    def _path(path: str | Path) -> Path:
        file = Path(path).expanduser()
        if not file.suffix:
            file = file.with_suffix(".mod")
        if file.suffix.lower() != ".mod":
            raise ValueError("dynare requires a .mod program")
        return file

    def inspect(self, path: str | Path, *,
                defines: Mapping[str, int | float | bool] | None = None,
                data: Any = None) -> ModInspectionReport:
        """Check the active program without executing commands or fitting data.

        Ordinary files receive syntax and optional schema checks. The dedicated
        OccBin reader also validates calibration and builds its regime equations.
        A clear report does not establish determinacy or convergence.
        """
        from dataclasses import replace
        from .dsge.inspection import ModInspectionReport, ModIssue, inspect_mod

        file = self._path(path)
        report = inspect_mod(file, ordered=True, data=data, defines=defines)
        kind = _kind(getattr(report, "_expanded_source", ""))
        if kind == "dynare":
            return report
        if kind != "occbin":
            return replace(report, issues=(ModIssue(
                "PUREMACRO_EXTENSION", "unsupported", f"This is a {kind} file.",
                "Use pm.load(path).solve() for PureMacro extensions."), *report.issues))
        # OccBin has its own grammar. Never present the ordinary parser's
        # diagnostics for regime tags as genuine errors in an OccBin program.
        from .dsge.occbin_mod import inspect_occbin
        occ_report = inspect_occbin(file, path=file, defines=defines, data=data)
        if occ_report.source_hashes and dict(occ_report.source_hashes) != report.source_hashes:
            return ModInspectionReport(
                report.source_hashes, "occbin", True, "incomplete", {}, (),
                (ModIssue("OCCBIN_INPUT", "unsupported",
                          "Sources changed or a helper was not consumed by the OccBin reader.",
                          "Check the constraint names, regime equations, calibration and surprise dates."),),
                defines=dict(defines or {}),
            )
        return occ_report

    def theoretical(
        self, path: str | Path, *, params: Mapping[str, float] | None = None,
        defines: Mapping[str, int | float | bool] | None = None,
        data: Path | None = None,
        order: int | None = None,
        refine_steady_state: bool = False,
    ) -> Any:
        """Solve the structural model without drawing observations.

        This explicit alternative returns a TheoreticalStudy with the native
        solution, impulse responses and an omissions list. For ordinary models
        it takes the order and response horizon from the first stoch_simul
        (40 dates for irf=0). Use order=1 to linearize explicitly. PAC
        models return structural VAR weights. A heterogeneous model may need
        data=Path(directory) to authorize a saved household steady state.
        """
        from .dsge._theoretical import theoretical
        return theoretical(self._path(path), params=params, defines=defines, data=data,
                           order=order, refine_steady_state=refine_steady_state)

    def bind(self, name: str, data: Any, *, units: Mapping[str, str]) -> Any:
        """Bind the exact estimation datafile name to an observed PeriodIndex panel.

        Use one unit description per observable. Values must already be in the
        input units expected by the model. No files are opened by this operation.
        """
        from .dsge._binding import bind
        return bind(name, data, units)

    def observed_windows(
        self, path: str | Path, *, data: Any,
        params: Mapping[str, float] | None = None,
        defines: Mapping[str, int | float | bool] | None = None,
        system_priors: Mapping[str, tuple[float, float]] | None = None,
    ) -> Any:
        """Compare the declared estimation samples at one calibration.

        Use pm.dynare.bind for data. The structural stoch_simul must precede
        estimation. The stationary filter restarts for each window. Optional
        system_priors give (mean, std) for normal factors on parameter-only #
        locals. These are reported separately. No host code or estimation runs.
        """
        from .dsge._binding import observed_windows
        return observed_windows(self._path(path), data, params, defines, system_priors)

    def observed(
        self, path: str | Path, *, data: Any,
        params: Mapping[str, float] | None = None,
        defines: Mapping[str, int | float | bool] | None = None,
    ) -> Any:
        """Score observed levels under a calibrated first-order stoch_simul model.

        Pass a dated DataFrame of endogenous variables in model units. Each row
        contributes to the Gaussian likelihood. No burn-in, synthetic observations,
        parameter fitting, postprocessing scripts or estimation commands run.
        """
        from .dsge._observed import observed
        study = self.theoretical(path, params=params, defines=defines, order=1)
        return observed(study, data)

    def __call__(
        self, path: str | Path, *,
        params: Mapping[str, float] | None = None,
        defines: Mapping[str, int | float | bool] | None = None,
        data: Any = None,
        sigma: Any = None,
        refine_steady_state: bool = False,
    ) -> Any:
        """Run a supported Dynare program entirely in Python, in source order.

        A missing suffix means .mod. File-based data access requires an explicit
        directory (data=Path(...)). Return the command invocations and numerical
        results, or the regime solution for OccBin. Unsupported constructs raise
        diagnostics. There is no automatic external runner or host script fallback.

        For separate compilation, inspection or policy solves, use load(path).
        """
        file = self._path(path)
        from .dsge.inspection import inspect_mod

        report = inspect_mod(file, ordered=True, defines=defines, data=data)
        if refine_steady_state and report.entry_point != "heterogeneity":
            raise ValueError("refine_steady_state requires a heterogeneous model")
        if report.entry_point == "commitment":
            from .dsge._commitment import run_commitment
            return run_commitment(report, data=data, params=params, sigma=sigma)
        if report.entry_point == "pac":
            from .dsge._pac import run_pac
            return run_pac(file, data=data, params=params, defines=defines, sigma=sigma)
        if report.entry_point == "heterogeneity":
            from .dsge._heterogeneity import run_heterogeneity
            return run_heterogeneity(report, data=data, params=params, sigma=sigma,
                                     refine_steady_state=refine_steady_state)
        model = load(file, params=params, defines=defines)
        if model.kind not in {"dynare", "occbin"}:
            raise ValueError("This file uses a PureMacro extension. Use load(path).solve() instead.")
        return model.run(data=data, sigma=sigma)


dynare = _Dynare()


def _kind(text: str) -> str:
    import re

    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"(?m)(?://|%).*$", "", text)
    commands = [line.strip() for line in text.split(";")]
    if "occbin_constraints" in commands:
        return "occbin"
    if "pension_ge" in commands:
        return "pension_ge"
    if "lifecycle" in commands:
        return "lifecycle"
    if "two_asset_economy" in commands:
        return "two_asset_economy"
    if "unknowns" in commands:
        return "economy"
    if "risk_types" in commands:
        return "risk_ha"
    if "household" in commands:
        return "ha"
    if "olg" in commands:
        return "olg"
    if any(re.match(r"state\s+\w+\s*=", line) or re.fullmatch(r"bellman\s*(?:\(.*\))?", line, re.S)
           for line in commands):
        return "dp"
    return "dynare"


def _audit_grid(problem):
    """Deterministic space-filling test points and boundary checks."""
    import numpy as np
    from scipy.stats import qmc

    domain = np.asarray(problem.domain)
    d = len(domain)
    unit = qmc.Halton(d=d, scramble=True, seed=146).random(192)
    faces = np.repeat(np.full((1, d), 0.5), 2 * d, axis=0)
    faces[np.arange(2 * d), np.arange(2 * d) // 2] = np.arange(2 * d) % 2
    unit = np.concatenate([unit, faces])
    return domain[:, 0] * (1.0 - unit) + domain[:, 1] * unit


class DynamicModel:
    """Validated file, its underlying specification and reproducible solve options."""

    def __init__(self, path, *, params, companion, kind, defines=None):
        from .dp.modfile import _read_source

        self.path = Path(path).expanduser().resolve()
        self._params = deepcopy(dict(params or {}))
        self.companion: Path | None = None
        self._recursive: Any = None
        self.spec: Any
        self._sequence_cache: Any = None
        self._sources: dict[Path, str] = {}
        raw = None
        if self.path.suffix.lower() == ".pm":
            if companion is not None or kind not in ("auto", "dynare"):
                raise ValueError("a .pm is itself a recursive Dynare companion")
            from .dsge.inspection import _read_source as read_companion
            from .dsge.recursive_mod import _parse

            companion = self.path
            raw = read_companion(companion)[0]
            self._recursive = _parse(raw)
            self.path = (companion.parent / self._recursive.source).resolve()
            kind = "dynare"
        if self.path.suffix.lower() != ".mod":
            raise ValueError("expected a .mod model or .pm companion")
        try:
            text, _, digest = _read_source(self.path)
        except UnicodeDecodeError:
            from .dsge.inspection import _read_source as read_dynare
            from .dsge._mod_text import source_hash
            text, _, _ = read_dynare(self.path)
            if _kind(text) not in {"dynare", "occbin"}:
                raise
            digest = source_hash(text)
        self._sources[self.path] = digest
        self.kind = _kind(text) if kind == "auto" else kind
        self._defines = dict(defines or {})
        # A root file may include the whole OccBin program or switch between
        # normal and constrained models. Dispatch on the active declarations.
        if (kind == "auto" and self.kind in ("dynare", "occbin") and "@#" in text
                and ("occbin_constraints" in text or "include" in text)):
            from .dsge._macro import DynareMacroError
            from .dsge._mod_text import _preprocess_with_provenance

            try:
                expanded, _ = _preprocess_with_provenance(
                    text, source=str(self.path), base_dir=self.path.parent, defines=self._defines)
            except DynareMacroError as exc:
                raise ValueError(f"{self.path.name}: {exc}") from exc
            self.kind = "occbin" if _kind(expanded) == "occbin" else "dynare"
        if self.kind not in ("dynare", "occbin") and self._defines:
            raise ValueError("Macro definitions require a Dynare file")
        if self.kind != "dynare" and companion is not None:
            raise ValueError("a recursive companion requires a Dynare model")
        if self.kind == "occbin":
            from .dsge.occbin_mod import read_occbin_mod

            self.spec = read_occbin_mod(self.path, params=self.params, defines=self.defines)
            self._calibration = dict(self.spec.parameter_values)
            if self.spec.source_hashes[str(self.path)] != digest:
                raise ValueError(f"{self.path.name} changed while loading, reload the model")
            self._sources.update({Path(p): h for p, h in self.spec.source_hashes.items()})
        elif self.kind == "dynare":
            from .dsge import read_mod
            from .dsge.inspection import _read_source as read_companion
            from .dsge.recursive_mod import _parse

            self.spec = read_mod(self.path, params=self.params, defines=self.defines)
            self._calibration = dict(self.spec.parameter_values)
            # The parser records the exact, unnormalised bytes of every active
            # include, including those introduced by another macro or include.
            if self.spec.source_hashes[str(self.path)] != digest:
                raise ValueError(f"{self.path.name} changed while loading, reload the model")
            self._sources.update({Path(p): h for p, h in self.spec.source_hashes.items()})
            candidate = (
                self.path.with_suffix(".pm")
                if companion is None
                else Path(companion).expanduser().resolve()
            )
            if companion is not None or candidate.is_file():
                from hashlib import sha256

                if raw is None:
                    raw = read_companion(candidate)[0]
                    self._recursive = _parse(raw)
                if (candidate.parent / self._recursive.source).resolve() != self.path:
                    raise ValueError("companion refers to another source model")
                self.companion = candidate
                self._sources[candidate] = sha256(raw.encode("utf8")).hexdigest()
        elif self.kind in ("dp", "ha", "risk_ha", "olg", "economy", "two_asset_economy", "lifecycle", "pension_ge"):
            from . import dp

            self.spec = {
                "two_asset_economy": dp.load_two_asset_economy,
                "lifecycle": dp.load_lifecycle,
                "pension_ge": dp.load_pension_ge,
                "economy": dp.load_economy,
                "dp": dp.load_mod,
                "ha": dp.load_ha,
                "risk_ha": dp.load_risk_ha,
                "olg": dp.load_olg,
            }[self.kind](self.path, params=self.params)
        else:
            raise ValueError("kind must be auto, dynare, occbin, dp, economy, two_asset_economy, lifecycle, pension_ge, ha, risk_ha or olg")
        if self.kind == "dp":
            self._dp_calibration = deepcopy(self.spec._params)
        self._loaded = (self.path, self.companion, self.kind)

    @property
    def params(self) -> Mapping[str, Any]:
        """Read-only fixed overrides. Reload to change the calibration."""
        return MappingProxyType(deepcopy(self._params))

    @property
    def defines(self) -> Mapping[str, int | float | bool]:
        """Initial Dynare macro switches, separate from the economic calibration."""
        return MappingProxyType(self._defines)

    @property
    def source_hashes(self) -> dict[str, str]:
        """SHA-256 of the loaded files, labelled by role without disclosing paths.

        Includes are numbered in file order (sorted resolved paths) so
        changing a calibration does not renumber the remaining sources.
        """
        source, companion, _ = self._loaded
        hashes = {"model": self._sources[source]}
        if companion is not None:
            hashes["companion"] = self._sources[companion]
        includes = sorted(p for p in self._sources if p not in (source, companion))
        hashes.update({f"include_{i}": self._sources[p] for i, p in enumerate(includes, start=1)})
        return hashes

    def _unchanged(self):
        from hashlib import sha256

        from .dp.modfile import _MAX_SOURCE

        if (self.path, self.companion, self.kind) != self._loaded:
            raise ValueError("source selection changed since load, reload the model")
        if self.kind in ("dynare", "occbin") and self.spec.parameter_values != self._calibration:
            raise ValueError("Dynare calibration changed since load, reload the model with params")
        if self.kind == "dp":
            import numpy as np

            if self.spec._params.keys() != self._dp_calibration.keys() or any(
                not np.array_equal(self.spec._params[k], v) for k, v in self._dp_calibration.items()
            ):
                raise ValueError("DP calibration changed since load, reload the model with params")
        for p, digest in self._sources.items():
            try:
                with p.open("rb") as f:
                    observed = sha256(f.read(_MAX_SOURCE + 1)).hexdigest()
            except OSError as exc:
                raise ValueError(f"{p.name} unavailable since load, reload the model") from exc
            if observed != digest:
                raise ValueError(f"{p.name} changed since load, reload the model")

    def diagnose(
        self, *, method: str | None = None, parameters: Sequence[str] = (),
        moments: Sequence[str] = (), strict: bool = False,
    ) -> QualityReport:
        """Inspect the model before solving for policies. Dynare checks can compute a steady state.

        For Bellman models, optionally check a solver override or a moment design.
        Counting moments only establishes a necessary condition for identification.
        """
        from ._model_checks import diagnose

        self._unchanged()
        report = diagnose(self, method, parameters, moments)
        return report.require() if strict else report

    def jacobian(self, **options: Any):
        """Differentiate a coupled equilibrium, holding the file and overrides fixed."""
        self._unchanged()
        if self.kind == "two_asset_economy":
            result = self.spec.jacobian(**options)
            self._unchanged()
            return result
        if self.kind != "economy":
            raise ValueError("jacobian requires a coupled economy")
        from .dp.economy_jacobian import economy_jacobian

        result = economy_jacobian(self.path, params=self.params, **options)
        self._unchanged()
        return result

    def transition_jacobian(
        self, *, inputs: Sequence[str] | None = None, outputs: Sequence[str] | None = None,
        dates: Sequence[int] | None = None, step: float = 2e-6,
        diagnostic_tol: float = 1e-3, strict: bool = True, verify: bool = False,
    ):
        """Differentiate the announced reform at selected dates, by default all.

        Each change is known at date zero. The original distribution and
        terminal continuation are fixed. Evaluate batches of perturbed paths
        with date-specific prices, policies and distributions. Check one-sided
        slopes both separately and along the equilibrium price response.
        verify=True additionally re-solves each intervention at half step.
        Use jacobian(dates=...) for the independent serial implementation.
        """
        self._unchanged()
        if self.kind != "economy" or not self.spec.periods:
            raise ValueError("transition_jacobian requires a one-asset economy with a declared transition")
        return self.jacobian(
            inputs=inputs, outputs=outputs, dates=range(self.spec.periods) if dates is None else dates,
            step=step, diagnostic_tol=diagnostic_tol, strict=strict, verify=verify, method="batched",
        )

    def sequence_jacobian(
        self, *, periods: int | None = None, inputs: Sequence[str] | None = None,
        outputs: Sequence[str] | None = None, step: float = 2e-6,
        diagnostic_tol: float = 1e-3, strict: bool = True, cache: bool = True,
    ):
        """Differentiate every date around the initial stationary economy.

        This intentionally ignores transition shocks and terminal changes.
        Each intervention is announced at date zero. Both endpoints remain
        at the initial stationary levels. Use jacobian(dates=...) for slopes
        along an actual reform or independent nonlinear verification.

        The household block uses the fake-news recursion. Diagnostics screen
        one-sided partial slopes, market inversion and accounting. The last
        request is cached on this loaded model. Returned tables are copies.
        Pass cache=False to bypass both cache lookup and storage.
        """
        self._unchanged()
        if self.kind != "economy":
            raise ValueError("sequence_jacobian requires a one-asset economy")
        if not isinstance(cache, bool) or not isinstance(strict, bool):
            raise ValueError("cache and strict must be boolean")
        from .dp._economy_sequence import sequence_jacobian
        from .dp.economy_jacobian import _names

        model = self.spec
        names = list(model.inputs)
        available = [*model.unknowns, *model._macro, *model._aggregates]
        selected = _names(names if inputs is None else inputs, names, "inputs")
        requested = _names(available if outputs is None else outputs, available, "outputs")
        T = model.periods if periods is None else periods
        key = (type(T), T, tuple(selected), tuple(requested), type(step), step,
               type(diagnostic_tol), diagnostic_tol, strict)
        if cache and self._sequence_cache is not None:
            owner, options, result = self._sequence_cache
            if model is owner and key == options:
                return deepcopy(result)
        result = sequence_jacobian(
            model, periods=T, inputs=selected, outputs=requested, step=step,
            diagnostic_tol=diagnostic_tol, strict=strict, digest=self.source_hashes["model"],
        )
        self._unchanged()
        if cache:
            self._sequence_cache = (model, key, deepcopy(result))
        return result

    def robustness(self, **options: Any):
        """Study numerical sensitivity of a declared economy transition."""
        self._unchanged()
        if self.kind not in ("economy", "pension_ge"):
            raise ValueError("robustness requires a coupled economy or pension_ge with a transition")
        result = self.spec.robustness(**options)
        self._unchanged()
        result.metadata.update(source_hashes=self.source_hashes, params=dict(self.params))
        return result

    def structure(self, *, static: bool = False, all_dates: bool = False):
        """Inspect matched household markets or a Dynare system before solving.

        For one-asset economies return a table indexed by the matched unknown.
        The static and all_dates options apply only to Dynare systems.
        """
        self._unchanged()
        if self.kind == "economy":
            if static or all_dates:
                raise ValueError("static and all_dates require a Dynare model")
            return self.spec.market_structure()
        if self.kind != "dynare":
            raise ValueError("structure requires a Dynare model or a one-asset economy")
        from .dsge.structure import model_structure

        return model_structure(self.spec, static=static, all_dates=all_dates)

    def run(self, *, data: Any = None, sigma: Any = None):
        """Execute a Dynare command program in file order at the loaded calibration.

        Ordinary programs return DynareCommandResults with each invocation.
        OccBin programs return the piecewise and unconstrained paths.
        Use solve() for a local solution without executing the program.
        """
        self._unchanged()
        if self.kind == "occbin":
            if sigma is not None or (data is not None and not getattr(self.spec, "has_smoother", False)):
                raise ValueError("OccBin uses the surprise declared in the file")
            path_result = (
                self.spec.run(data=data)
                if getattr(self.spec, "has_smoother", False)
                else self.spec.run()
            )
            self._unchanged()
            return path_result
        if self.kind != "dynare":
            raise ValueError("run requires a Dynare command program")
        result = self.spec.execute_mod_commands(data=data, sigma=sigma, ordered=True)
        self._unchanged()
        return result

    def solve(self, **options: Any) -> Any:
        """Solve a household, an economy or a Dynare specification.

        A bare Dynare solve uses local perturbation. With a recursive companion
        select projection, time_iteration or perturbation in observation space.
        method='declared' follows the solve declaration of that companion.
        """
        self._unchanged()
        if self.kind == "occbin":
            if options:
                raise ValueError("Use run() and set OccBin options in the .mod file")
            return self.run()
        if self.kind == "dynare" and "params" in options:
            raise ValueError("Use load(path, params=...) to change a file's fixed calibration")
        if self.kind == "dp":
            from .dp import solve_mod

            result: Any = solve_mod(self.path, params=self.params, **options)
        elif self.kind == "dynare" and options.get("method") in (
            "projection", "time_iteration", "perturbation", "declared"
        ):
            if self.companion is None:
                if options["method"] != "perturbation":
                    raise ValueError("This method needs a .pm companion declaring observations and domains")
                result = self.spec.solve(**{k: v for k, v in options.items() if k != "method"})
            else:
                from .dsge.recursive_mod import _solve_recursive_loaded

                result = _solve_recursive_loaded(
                    self._recursive, self.spec, self._sources[self.companion], **options
                )
            self._unchanged()
        else:
            result = self.spec.solve(**options)
        return record(self, result, "solve", **options)

    def balance_pension(self, **options: Any) -> Any:
        """Balance payroll and gross estates against pension payments at fixed prices."""
        self._unchanged()
        if self.kind != "lifecycle":
            raise ValueError("balance_pension requires a lifecycle model with fixed prices")
        from .dp import balance_pension

        result = balance_pension(self.spec, **options)
        return record(self, result, "balance_pension", **options)

    def _require_static_dynare(self, guess: Any, exo_values: Any = None) -> None:
        if self.kind != "dynare" or len(self.spec.equation_names) != len(self.spec.variables):
            raise ValueError("A square Dynare system is required for the static equations")
        for label, values, names in (("guess", guess, self.spec.variables),
                                     ("exo_values", exo_values, self.spec.shocks)):
            if isinstance(values, Mapping):
                unknown = set(values).difference(names)
                if unknown:
                    raise ValueError(f"Unknown names in {label}: {sorted(map(str, unknown))}")

    def steady_state(self, **options: Any) -> Any:
        """Solve a stationary economy or verify a Dynare model's static equations.

        For Dynare, return a dictionary of levels at the loaded calibration.
        Pass guess, tol or exo_values to the static solver. No commands run.
        """
        self._unchanged()
        if self.kind == "dynare":
            self._require_static_dynare(options.get("guess"), options.get("exo_values"))
            if "params" in options:
                raise ValueError("Use load(path, params=...) to change a file's fixed calibration")
            levels = self.spec.steady(**options)
            self._unchanged()
            return levels
        if self.kind not in ("ha", "risk_ha", "olg", "economy", "two_asset_economy", "pension_ge"):
            raise ValueError("steady_state needs an HA, OLG, named-market economy or Dynare model")
        return record(self, self.spec.steady_state(**options), "steady_state", **options)

    def linearize_steady_state(
        self, *, parameters: Sequence[str],
        guess: Mapping[str, float] | Sequence[float] | None = None,
        tol: float = 1e-10, step: float = 1e-5,
    ) -> EquilibriumLinearization:
        """Differentiate a square Dynare steady state at zero innovations.

        Call .sensitivity() on the result for local derivatives of levels.
        Checked central differences act on the static residuals at fixed
        levels. Perturbing a calibration input recomputes steady_state_model
        outputs. Other top-level parameter assignments stay fixed.
        """
        self._unchanged()
        self._require_static_dynare(guess)
        from .core import EquilibriumSystem, linearize_equilibrium
        from .dsge.structure import model_structure

        if isinstance(parameters, (str, bytes)) or not isinstance(parameters, Sequence):
            raise ValueError("parameters must be an ordered sequence of names")
        names = tuple(parameters)
        # The returned system retains this callback. Keep its calibration and
        # the expressions needed by recalibrate independent of the live file.
        spec = deepcopy(self.spec)
        rows = model_structure(spec, static=True).equations

        def residual(levels, theta):
            at = spec if tuple(theta) == base else spec.recalibrate(dict(zip(names, theta)))
            return at.static_residuals(levels)

        system = EquilibriumSystem(
            residual, spec.variables, names, equation_names=tuple(row.name for row in rows),
            label="Dynare steady state",
        )
        unknown = set(names) - spec.parameter_values.keys()
        if unknown:
            raise ValueError(f"Unknown parameters: {sorted(unknown)}")
        outputs = set(names).intersection(spec.calibrated_parameters)
        if outputs:
            raise ValueError(f"Choose inputs to steady_state_model instead of its outputs {sorted(outputs)}")
        base = tuple(spec.parameter_values[name] for name in names)
        steady = spec.steady(guess=guess, tol=tol)
        result = linearize_equilibrium(
            system, [steady[name] for name in spec.variables], base, step=step, residual_tol=tol,
        )
        self._unchanged()
        return result

    def transition(
        self, *, periods: int, paths: Mapping[str, Any], terminal: Mapping[str, float] | None = None
    ) -> Any:
        """Replace a named-market economy's file paths with a new announced intervention."""
        self._unchanged()
        if self.kind not in ("economy", "two_asset_economy"):
            raise ValueError("transition overrides require an economy with named inputs and unknowns")
        result = self.spec.transition(periods=periods, paths=paths, terminal=terminal)
        return record(self, result, "transition", periods=periods, paths=paths, terminal=terminal)

    def estimate(
        self,
        *,
        bounds: Mapping[str, tuple[float, float]],
        targets=None,
        data=None,
        method: str | None = None,
        parameters: Sequence[str] | None = None,
        **options: Any,
    ) -> Any:
        """Fit HA or stationary DP models to named targets. DP also accepts data columns.

        Data columns must match moment names. No sampling covariance is
        assumed. For panels supply the appropriate covariance of the estimates.
        A simulated fit also needs a DPSimulation experiment.
        """
        import numpy as np
        import pandas as pd

        from .dp import DPSimulation, estimate_mod

        self._unchanged()
        if self.kind in ("ha", "risk_ha"):
            from .dp.ha_estimation import estimate_ha
            if data is not None or targets is None or method not in (None, "exact"):
                raise ValueError("HA estimation requires explicit targets and exact stationary moments")
            if parameters is not None and tuple(parameters) != tuple(bounds):
                raise ValueError("parameter names and order must match bounds")
            if "params" in options or set(bounds).intersection(self.params or {}):
                raise ValueError("set only fixed parameters when calling load")
            ha_result = estimate_ha(self.path, targets=targets, bounds=bounds, params=self.params, **options)
            return record(self, ha_result, "estimate", targets=targets, bounds=bounds, **options)
        if self.kind != "dp":
            raise ValueError("moment estimation requires a stationary Bellman model")
        if (data is None) == (targets is None):
            raise ValueError("specify exactly one of data or targets")
        if data is not None:
            if not isinstance(data, pd.DataFrame) or data.empty or data.columns.has_duplicates:
                raise ValueError("data must be a nonempty DataFrame of named moment observations")
            if (
                not all(
                    pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_complex_dtype(dtype)
                    for dtype in data.dtypes
                )
                or not np.isfinite(data.to_numpy(dtype=float)).all()
            ):
                raise ValueError("all moment columns must be finite and numeric")
            targets = data.mean().to_dict()
        if parameters is not None and tuple(parameters) != tuple(bounds):
            raise ValueError("parameter names and order must match bounds")
        simulation = options.get("simulation")
        if simulation is not None and not isinstance(simulation, DPSimulation):
            raise ValueError("simulation must be a DPSimulation experiment")
        if "params" in options:
            raise ValueError("set fixed parameters when calling load")
        inferred = (
            "exact"
            if simulation is None
            else ("indirect" if simulation.statistics is not None else "smm")
        )
        if method is not None and method != inferred:
            raise ValueError(f"requested method does not match {inferred} design")
        result = estimate_mod(self.path, params=self.params, targets=targets, bounds=bounds, **options)
        return record(self, result, "estimate", targets=targets, bounds=bounds, **options)

    def compare_methods(self, *, methods: Sequence[str], **options: Any) -> Any:
        """Compare numerical methods at a fixed calibration and common evaluation points."""
        from ._method_comparison import compare_methods

        self._unchanged()
        result = compare_methods(self, methods=methods, **options)
        self._unchanged()
        return result

    def compare(
        self,
        *,
        methods: Sequence[str] = ("perturbation1", "global"),
        shocks: Any = None,
        periods: int | None = None,
        points: Any = None,
        baseline: Any = None,
        initial_lags: Mapping[str, float] | None = None,
        adaptive: bool | None = None,
        strict: bool = False,
        **options: Any,
    ) -> Any:
        """Compare local and global policies, optionally replaying the same innovations.

        Set shocks to a mapping from innovation names to impact sizes or
        sequences, or a dated DataFrame. Zero-fill unspecified innovations
        and any remaining dates. Baseline mappings use the same dates. Units are those of the source declarations.
        Omitting shocks returns the policy comparison. The default grid uses
        192 deterministic Halton draws and face midpoints. With no explicit
        method for the grid, select adaptive refinement for complementarity
        and Chebyshev time iteration for smooth systems.
        """
        import numpy as np
        import pandas as pd

        from .dsge import simulate_local_global
        from .dsge.local_global import _solve_loaded
        from .dsge.recursive_mod import _compile

        self._unchanged()
        if self.companion is None:
            raise ValueError(
                "comparison needs a .pm companion with explicit observations, domains and controls"
            )
        if tuple(methods) not in (
            ("perturbation1", "global"),
            ("perturbation1", "perturbation2", "global"),
        ):
            raise ValueError("use perturbation1, optionally perturbation2, then global")
        if not isinstance(strict, bool) or adaptive is not None and not isinstance(adaptive, bool):
            raise ValueError("strict and adaptive must be boolean")
        if shocks is None and (periods is not None or initial_lags is not None or baseline is not None):
            raise ValueError("periods, initial_lags and baseline require shocks")

        def shock_table(shocks, periods, dates=None):
            if not shocks or set(shocks) - set(self.spec.shocks):
                raise ValueError(f"specify source innovations from {tuple(self.spec.shocks)}")
            arrays = {name: np.atleast_1d(value) for name, value in shocks.items()}
            if any(
                x.ndim != 1 or not len(x) or x.dtype.kind not in "ifu" or not np.isfinite(x).all()
                for x in arrays.values()
            ):
                raise ValueError("shock sizes must be finite numeric scalars or sequences")
            longest = max(map(len, arrays.values()))
            if periods is None:
                periods = longest
            if (
                isinstance(periods, bool)
                or not isinstance(periods, (int, np.integer))
                or periods < longest
            ):
                raise ValueError("periods must be an integer covering each supplied innovation sequence")
            table = pd.DataFrame(0.0, index=pd.RangeIndex(periods), columns=self.spec.shocks)
            for name, x in arrays.items():
                table.loc[: len(x) - 1, name] = x.astype(float)
            if dates is not None:
                table.index = dates
            return table

        if isinstance(shocks, Mapping):
            shocks = shock_table(shocks, periods)
        elif periods is not None:
            raise ValueError("for a dated matrix the row count supplies periods")
        if isinstance(baseline, Mapping):
            from .dsge.paths import _innovations

            shocks = _innovations(shocks, tuple(self.spec.shocks), "innovations")
            baseline = shock_table(baseline, len(shocks), shocks.index)
        if "base_dir" in options or "params" in options:
            raise ValueError("set the source path and calibration when calling load")
        digest = self._sources[self.companion]
        quadrature = options.pop("quadrature_order", 3)
        problem = _compile(self._recursive, self.spec, quadrature, digest)
        if adaptive is None:
            adaptive = bool(problem.complementarity) and not ({"orders", "basis"} & options.keys())
        if problem.complementarity:
            options.setdefault("project_bounds", True)
        if points is None:
            points = _audit_grid(problem)
        result: Any = _solve_loaded(
            self._recursive, self.spec, digest, problem,
            local_order=len(methods) - 1,
            points=points,
            adaptive=adaptive,
            strict=strict,
            **options,
        )
        points = result.global_audit.points.to_numpy()
        if shocks is not None:
            result = simulate_local_global(
                result, shocks, baseline=baseline, initial_lags=initial_lags, strict=strict
            )
        return record(self, result, "compare", methods=methods, adaptive=adaptive,
                      quadrature_order=quadrature, points=points, **options)
