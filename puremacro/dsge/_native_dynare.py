"""100% pure-Python Native Dynare runner and offline reference bundle loader.

Executes ``.mod`` programs natively in Python with zero external MATLAB,
GNU Octave, or C++ preprocessor subprocess dependencies, and loads offline
reference bundles (``.json``, ``.npz`` with ``allow_pickle=False``, or numeric
SciPy ``loadmat`` ``.mat`` archives) for deterministic parity comparisons.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd


_EXTERNAL_ENGINE_REMOVED = (
    "External MATLAB/Octave execution has been removed; puremacro runs .mod programs "
    "100% natively in Python. Pass reference='<bundle.json|.npz|.mat>' to load offline "
    "Dynare reference artifacts."
)


@dataclass(frozen=True)
class DynareRun:
    """Pure-Python Dynare execution summary or loaded offline reference bundle.

    Steady levels come from ``dr.ys`` / ``steady_state``. IRFs use row 0 for impact.
    """

    engine: str
    version: str
    dynare_version: str
    project_root: Path
    model: str
    source_hashes: dict[str, str]
    defines: dict[str, int | float]
    steady: pd.Series
    irfs: pd.DataFrame
    log: str
    outdir: Path | None
    ghx: pd.DataFrame | None = None
    ghu: pd.DataFrame | None = None
    eigenvalues: np.ndarray | None = None
    mean: pd.Series | None = None
    variance: pd.Series | None = None
    summary: str = ""

    @property
    def steady_state(self) -> pd.Series:
        """Alias for ``steady`` matching PureMacro model solution objects."""
        return self.steady

    @property
    def returncode(self) -> int:
        """Pure-Python execution exit status (0 on completed run)."""
        return 0

    @classmethod
    def from_reference(
        cls,
        reference: str | Path | Mapping[str, Any],
        *,
        model_path: str | Path | None = None,
        project_root: str | Path | None = None,
        defines: Mapping[str, int | float | bool] | None = None,
        outdir: str | Path | None = None,
    ) -> DynareRun:
        """Construct a :class:`DynareRun` from an offline ``.json``, ``.npz``, ``.mat``, or dict bundle."""
        from .dynare_results import (
            _irfs_as_dict,
            _to_plain_dict,
            load_dynare_dr,
            load_dynare_moments,
            load_reference_payload,
        )

        raw = load_reference_payload(reference)
        oo = _to_plain_dict(raw.get("oo_", {})) if isinstance(raw.get("oo_"), Mapping) else {}
        meta = raw.get("__meta__", {}) if isinstance(raw.get("__meta__"), Mapping) else {}

        macros = _normalize_defines(defines)
        src_path = Path(model_path).expanduser().resolve() if model_path is not None else None
        if project_root is not None:
            root = Path(project_root).expanduser().resolve()
        elif src_path is not None:
            root = src_path.parent
        elif isinstance(reference, (str, Path)):
            root = Path(reference).expanduser().resolve().parent
        else:
            root = Path.cwd()

        model_rel = (
            src_path.relative_to(root).as_posix()
            if (src_path is not None and src_path.is_relative_to(root))
            else (src_path.name if src_path is not None else str(meta.get("model", "reference.mod")))
        )
        hashes: dict[str, str] = dict(meta.get("source_hashes") or {})
        if not hashes and src_path is not None and src_path.is_file():
            hashes[model_rel] = sha256(src_path.read_bytes()).hexdigest()

        ghx_df: pd.DataFrame | None = None
        ghu_df: pd.DataFrame | None = None
        steady = pd.Series(dtype=float, name="steady")
        var_names: tuple[str, ...] = ()

        if isinstance(oo.get("dr"), Mapping) and "ghx" in oo["dr"] and "ghu" in oo["dr"]:
            dr1 = load_dynare_dr(raw, order=1)
            ghx_df = dr1.ghx
            ghu_df = dr1.ghu
            steady = dr1.ys.rename("steady")
            var_names = dr1.variable_names
        elif oo.get("steady_state") is not None:
            vals = np.atleast_1d(np.asarray(oo["steady_state"], dtype=float)).ravel()
            M_ = _to_plain_dict(raw.get("M_", {})) if isinstance(raw.get("M_"), Mapping) else {}
            from .dynare_results import _extract_name_list

            names = _extract_name_list(M_.get("endo_names")) if M_.get("endo_names") is not None else []
            idx = names if len(names) == len(vals) else [f"y{i + 1}" for i in range(len(vals))]
            steady = pd.Series(vals, index=idx, name="steady")
            var_names = tuple(idx)

        irfs_df = pd.DataFrame()
        if oo.get("irfs") is not None:
            irfs_map = _irfs_as_dict(oo["irfs"])
            if irfs_map:
                irfs_df = pd.DataFrame(
                    {str(k): np.atleast_1d(np.asarray(v, dtype=float)).ravel() for k, v in irfs_map.items()}
                )
                irfs_df.index.name = "h"

        mean_s: pd.Series | None = None
        var_s: pd.Series | None = None
        try:
            moms = load_dynare_moments(raw)
            if moms["mean"].size and (not var_names or moms["mean"].size == len(var_names)):
                idx_mean: list[Any]
                if var_names:
                    idx_mean = list(var_names)
                else:
                    idx_mean = list(range(moms["mean"].size))
                mean_s = pd.Series(moms["mean"].ravel(), index=idx_mean, name="mean")
            if moms["var"].size:
                v_arr = moms["var"]
                diag_v = np.diag(v_arr) if v_arr.ndim == 2 else v_arr.ravel()
                if not var_names or len(diag_v) == len(var_names):
                    idx_var: list[Any]
                    if var_names:
                        idx_var = list(var_names)
                    else:
                        idx_var = list(range(len(diag_v)))
                    var_s = pd.Series(diag_v, index=idx_var, name="variance")
        except (KeyError, TypeError, ValueError):
            pass

        eigs: np.ndarray | None = None
        if isinstance(oo.get("dr"), Mapping) and oo["dr"].get("eigval") is not None:
            eigs = np.asarray(oo["dr"]["eigval"])

        out_path = Path(outdir).expanduser().resolve() if outdir is not None else None
        dyn_ver = str(meta.get("dynare_version", raw.get("dynare_version", "reference")))
        eng_ver = str(meta.get("engine_version", "offline"))
        summary = f"Offline Dynare reference ({dyn_ver}): {len(steady)} variables, {irfs_df.shape[1]} IRF series"
        return cls(
            engine="reference",
            version=eng_ver,
            dynare_version=dyn_ver,
            project_root=root,
            model=model_rel,
            source_hashes=hashes,
            defines=macros,
            steady=steady,
            irfs=irfs_df,
            log="",
            outdir=out_path,
            ghx=ghx_df,
            ghu=ghu_df,
            eigenvalues=eigs,
            mean=mean_s,
            variance=var_s,
            summary=summary,
        )

    def compare(self, model: Any) -> pd.DataFrame:
        """Run the same first-order program in Python and report maximum absolute errors.

        Require identical inputs, selected series and dates. The ordered
        command selection already starts at impact and contains exactly
        the requested number of dates. No steady state is imposed.
        """
        if model.kind != "dynare" or model.params or dict(model.defines) != self.defines:
            raise ValueError("Comparison requires a Dynare model with matching macros and no overrides")
        if self.project_root / self.model != model.path:
            raise ValueError("Comparison requires the same source path")
        for path, digest in model.spec.source_hashes.items():
            relative = Path(path).relative_to(self.project_root).as_posix()
            if self.source_hashes.get(relative) != digest:
                raise ValueError(f"Input differs from the native run: {relative}")
        if self.irfs.empty or self.steady.empty:
            raise ValueError("Comparison needs both native decision-rule levels and impulse responses")
        statements = [s for s in model.spec._ordered_inspection.statements if s.category == "command"]
        runs = [s for s in statements if s.name == "stoch_simul"]
        if (
            len(runs) != 1
            or runs[0] is not statements[-1]
            or runs[0].effective_options.get("order", 1) != 1
            or runs[0].effective_options.get("periods", 0) != 0
        ):
            raise ValueError("Comparison needs one final first-order stoch_simul with periods=0")
        program = model.run()
        local = next(i.selected_result for i in program.invocations if i.command == "stoch_simul")
        display = local._irf_display
        active = display.active_shocks if display else local.shock_names
        expected = {f"{v}_{s}" for v in local.variable_names for s in active}
        if (
            not self.steady.index.is_unique
            or not self.irfs.columns.is_unique
            or set(local.dr.ys.index) != set(self.steady.index)
            or expected != set(self.irfs)
            or not expected.issubset(local.irfs)
        ):
            raise ValueError("Different variable or IRF labels. Check auxiliary and inactive shocks.")
        if local.order != 1 or any(not local.irfs[k].index.equals(self.irfs.index) for k in expected):
            raise ValueError("First-order response horizon differs from the native run")
        rows = []
        for label, values, ref in [
            ("steady", local.dr.ys.reindex(self.steady.index).to_numpy(), self.steady.to_numpy()),
            (
                "irfs",
                np.column_stack([np.asarray(local.irfs[k]) for k in self.irfs]),
                self.irfs.to_numpy(),
            ),
        ]:
            diff = np.abs(values - ref)
            if not np.isfinite(diff).all():
                raise ValueError(f"Nonfinite {label} comparison")
            idx = np.unravel_index(diff.argmax(), diff.shape)
            name = self.steady.index[idx[0]] if label == "steady" else self.irfs.columns[idx[1]]
            rows.append(
                dict(
                    quantity=label,
                    count=diff.size,
                    max_abs_error=float(diff.max()),
                    worst_series=name,
                    horizon=None if label == "steady" else int(idx[0]),
                )
            )
        return pd.DataFrame(rows).set_index("quantity")


def _normalize_defines(defines: Mapping[str, int | float | bool] | None) -> dict[str, int | float]:
    macros: dict[str, int | float] = {}
    for key, val in (defines or {}).items():
        if (
            not isinstance(key, str)
            or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key)
            or type(val) not in (int, float, bool)
            or not math.isfinite(val)
        ):
            raise ValueError("Use numeric macro definitions with finite values and identifier names")
        macros[key] = int(val) if isinstance(val, bool) else val
    return macros


def _write_run_outputs(run: DynareRun, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    if not run.steady.empty:
        run.steady.to_csv(output / "steady.csv", header=True)
    if not run.irfs.empty:
        run.irfs.to_csv(output / "irfs.csv", index=True)
    meta = {
        "engine": run.engine,
        "engine_version": run.version,
        "dynare_version": run.dynare_version,
        "model": run.model,
        "defines": run.defines,
        "source_hashes": run.source_hashes,
        "status": "completed",
    }
    (output / "run.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_dynare(
    path: str | Path,
    *,
    reference: str | Path | Mapping[str, Any] | None = None,
    data: Any = None,
    defines: Mapping[str, int | float | bool] | None = None,
    macros: Mapping[str, int | float | bool] | None = None,
    engine: str = "native",
    executable: str | Path | None = None,
    dynare_path: str | Path | None = None,
    trusted: bool | None = None,
    project_root: str | Path | None = None,
    outdir: str | Path | None = None,
    timeout: float = 300,
) -> DynareRun:
    """Execute a ``.mod`` program 100% natively in Python or load an offline reference bundle.

    Zero external MATLAB, Octave, or C++ preprocessor processes are ever spawned.
    Passing ``engine in ('octave', 'matlab')``, ``executable``, or ``dynare_path``
    raises ``ValueError``.
    """
    if trusted is not None and trusted is not True:
        raise ValueError(
            "trusted must be True when specified; puremacro executes .mod files natively in Python."
        )
    if engine in ("octave", "matlab") or executable is not None or dynare_path is not None:
        raise ValueError(_EXTERNAL_ENGINE_REMOVED)
    if engine != "native":
        raise ValueError(f"engine must be 'native', got {engine!r}. {_EXTERNAL_ENGINE_REMOVED}")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    if defines is not None and macros is not None:
        raise ValueError("Specify at most one of defines or macros")

    macros = _normalize_defines(defines if defines is not None else macros)
    source = Path(path).expanduser().resolve(strict=True)
    if not source.is_file() or source.suffix.lower() != ".mod":
        raise ValueError("Use an existing .mod filename")
    root = source.parent if project_root is None else Path(project_root).expanduser().resolve(strict=True)
    if not root.is_dir() or not source.is_relative_to(root):
        raise ValueError("The model must be inside project_root")
    relative = source.relative_to(root)
    output = Path(outdir).expanduser().resolve() if outdir is not None else None
    if output is not None and output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")

    if reference is not None:
        ref_run = DynareRun.from_reference(
            reference,
            model_path=source,
            project_root=root,
            defines=macros,
            outdir=output,
        )
        if output is not None:
            _write_run_outputs(ref_run, output)
        return ref_run

    import puremacro
    from ..dynamic import dynare as pm_dynare, load as pm_load
    from .dynare import load_mod
    from .inspection import inspect_mod

    report = inspect_mod(source, ordered=True, defines=macros, data=data)
    rel_hashes: dict[str, str] = {}
    for p_str, digest in report.source_hashes.items():
        p_obj = Path(p_str)
        key = p_obj.relative_to(root).as_posix() if p_obj.is_relative_to(root) else p_obj.name
        rel_hashes[key] = digest

    steady = pd.Series(dtype=float, name="steady")
    irfs_df = pd.DataFrame()
    ghx_df: pd.DataFrame | None = None
    ghu_df: pd.DataFrame | None = None
    eigs: np.ndarray | None = None
    mean_s: pd.Series | None = None
    var_s: pd.Series | None = None
    summary_text = ""

    has_commands = any(s.category == "command" for s in report.statements)
    if has_commands or report.entry_point != "execute_mod_commands":
        cmd_res = pm_dynare(source, defines=macros, data=data)
        summary_text = cmd_res.summary() if hasattr(cmd_res, "summary") and callable(cmd_res.summary) else ""
        if hasattr(cmd_res, "steady_state") and isinstance(cmd_res.steady_state, pd.Series):
            steady = cmd_res.steady_state.rename("steady")
        elif getattr(cmd_res, "steady", None) is not None:
            steady = pd.Series(cmd_res.steady, dtype=float).rename("steady")

        stoch = getattr(cmd_res, "stoch_simul", None)
        if stoch is None and hasattr(cmd_res, "invocations"):
            for inv in reversed(getattr(cmd_res, "invocations", ())):
                if inv.command == "stoch_simul" and inv.selected_result is not None:
                    stoch = inv.selected_result
                    break
        if stoch is not None:
            dr = getattr(stoch, "dr", None)
            if dr is not None:
                steady = dr.ys.rename("steady")
                ghx_df = getattr(dr, "ghx", None)
                ghu_df = getattr(dr, "ghu", None)
            raw_irfs = getattr(stoch, "irfs", None)
            if isinstance(raw_irfs, Mapping) and raw_irfs:
                display = getattr(stoch, "_irf_display", None)
                if display is not None and getattr(display, "active_shocks", None):
                    active_cols = [
                        f"{v}_{s}"
                        for v in stoch.variable_names
                        for s in display.active_shocks
                        if f"{v}_{s}" in raw_irfs
                    ]
                    irfs_df = pd.DataFrame({k: np.asarray(raw_irfs[k], dtype=float) for k in active_cols})
                else:
                    irfs_df = pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in raw_irfs.items()})
                irfs_df.index.name = "h"
            moms = getattr(stoch, "moments", None)
            if moms is not None and hasattr(moms, "moments") and isinstance(moms.moments, pd.DataFrame):
                if "Mean" in moms.moments.columns:
                    mean_s = moms.moments["Mean"].rename("mean")
                if "Variance" in moms.moments.columns:
                    var_s = moms.moments["Variance"].rename("variance")
        chk = getattr(cmd_res, "check", None)
        if chk is not None and hasattr(chk, "eigenvalues"):
            eigs = np.asarray(chk.eigenvalues)
    else:
        dyn_m = pm_load(source, defines=macros)
        m1: Any
        if macros:
            from ._mod_text import _preprocess_with_provenance
            from .inspection import _read_source

            raw_txt, src_lbl, base_dir = _read_source(source)
            expanded_txt, _ = _preprocess_with_provenance(
                raw_txt, source=src_lbl, base_dir=base_dir, defines=macros
            )
            m1 = load_mod(expanded_txt, order=1)
        else:
            m1 = load_mod(source, order=1)
        dr1 = m1.decision_rules()
        steady = dr1.ys.rename("steady")
        ghx_df = dr1.ghx
        ghu_df = dr1.ghu
        if getattr(m1, "solution", None) is not None and hasattr(m1.solution, "eigenvalues"):
            eigs = np.asarray(m1.solution.eigenvalues)
        sim1 = m1.stoch_simul(order=1, irf=40, periods=0)
        if sim1.irfs:
            irfs_df = pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in sim1.irfs.items()})
            irfs_df.index.name = "h"
        if sim1.moments is not None and hasattr(sim1.moments, "moments"):
            if "Mean" in sim1.moments.moments.columns:
                mean_s = sim1.moments.moments["Mean"].rename("mean")
            if "Variance" in sim1.moments.moments.columns:
                var_s = sim1.moments.moments["Variance"].rename("variance")
        summary_text = sim1.summary()
        for p_obj, digest in dyn_m._sources.items():
            key = p_obj.relative_to(root).as_posix() if p_obj.is_relative_to(root) else p_obj.name
            rel_hashes[key] = digest

    ver = str(getattr(puremacro, "__version__", "7.3.0"))
    run = DynareRun(
        engine="native",
        version=ver,
        dynare_version=f"puremacro-native-{ver}",
        project_root=root,
        model=relative.as_posix(),
        source_hashes=rel_hashes,
        defines=macros,
        steady=steady,
        irfs=irfs_df,
        log=summary_text,
        outdir=output,
        ghx=ghx_df,
        ghu=ghu_df,
        eigenvalues=eigs,
        mean=mean_s,
        variance=var_s,
        summary=summary_text,
    )
    if output is not None:
        _write_run_outputs(run, output)
    return run


__all__ = ["DynareRun", "run_dynare"]
