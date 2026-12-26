"""Explicit, dated observation bindings and calibration-only window comparisons."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from ._ordered_datafile import _datafile_name


def _digest(frame: pd.DataFrame, labels: dict) -> str:
    # Include the alias, dates, frequency, column order and unit descriptions.
    h = sha256(json.dumps(labels, sort_keys=True, allow_nan=False).encode())
    h.update(frame.index.asi8.astype("<i8", copy=False).tobytes())
    h.update(frame.to_numpy(dtype="<f8", na_value=np.nan).tobytes(order="C"))
    return h.hexdigest()


@dataclass(frozen=True, eq=False)
class ObservationBinding:
    """A snapshot of a single named data source. Construct with pm.dynare.bind."""

    name: str
    _panel: pd.DataFrame = field(repr=False)
    _units: tuple[tuple[str, str], ...]
    sha256: str

    @property
    def metadata(self) -> dict[str, Any]:
        return {**_labels(self.name, self._panel, self._units), "sha256": self.sha256}

    def resolve(self, commands, varobs) -> pd.DataFrame:
        if not commands or any(c.options.get("datafile") != self.name for c in commands):
            raise ValueError(f"Each estimation must explicitly declare datafile={self.name!r}")
        frame = self._panel.copy(deep=True)
        if not varobs or len(set(varobs)) != len(varobs) or set(frame.columns) != set(varobs):
            raise ValueError("Binding columns must match the unique declared varobs exactly")
        if _digest(frame, _labels(self.name, frame, self._units)) != self.sha256:
            raise ValueError("Bound observations changed. Bind the data again.")
        return frame.loc[:, list(varobs)].copy()


def _labels(name, frame, units):
    return dict(datafile=name, first=str(frame.index[0]), last=str(frame.index[-1]),
                frequency=frame.index.freqstr, rows=len(frame), columns=list(frame.columns),
                units=dict(units))


def bind(name: str, data: pd.DataFrame, units: Mapping[str, str]) -> ObservationBinding:
    """Bind observed series by alias. No lookup on disk, filling or unit conversion."""
    name = _datafile_name(name)
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("Bind a nonempty DataFrame")
    index = data.index
    if (not isinstance(index, pd.PeriodIndex) or index.hasnans
            or not index.equals(pd.period_range(index[0], periods=len(index), freq=index.freq))):
        raise ValueError("Bind consecutive dates in a PeriodIndex with an explicit frequency")
    if (data.columns.has_duplicates or not all(isinstance(c, str) and c.strip() for c in data)
            or not isinstance(units, Mapping) or set(units) != set(data)
            or not all(isinstance(u, str) and u.strip() for u in units.values())):
        raise ValueError("Specify units for exactly the unique observed columns")
    if any(getattr(d, "kind", "") not in "iuf" for d in data.dtypes):
        raise ValueError("Bind finite, real numeric observations")
    frame = data.astype(float).copy(deep=True)
    frame.index = data.index.copy(deep=True)
    frame.columns = data.columns.copy(deep=True)
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Bind finite, real numeric observations")
    labels = tuple((k, units[k].strip()) for k in frame)
    return ObservationBinding(name, frame, labels, _digest(frame, _labels(name, frame, labels)))


@dataclass(frozen=True)
class WindowStudy:
    """Alternative likelihood windows at a fixed calibration, with independent filter starts."""

    windows: pd.DataFrame
    contributions: tuple[pd.Series, ...]
    restrictions: pd.DataFrame
    binding: dict[str, Any]
    source_hashes: dict[str, str]
    calibration: dict[str, float]
    defines: dict[str, int | float | bool]
    omissions: tuple[str, ...]


def _restrictions(solution, priors):
    fields = ["local", "value", "mean", "std", "log_density"]
    rows = []
    if priors is not None:
        if not isinstance(priors, Mapping):
            raise ValueError("system_priors maps a model-local name to a (mean, std) pair")
        values = solution._dag.evaluate_locals(solution._params)
        for key, pair in priors.items():
            if key not in values or not math.isfinite(values[key]):
                raise ValueError(f"Expected a finite parameter-only model local, got {key!r}")
            if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                    or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                               and math.isfinite(v) for v in pair) or pair[1] <= 0):
                raise ValueError("Expected a finite prior mean and positive standard deviation")
            mean, std = pair
            z = (values[key] - mean) / std
            density = -0.5 * (math.log(2 * math.pi) + z * z) - math.log(std)
            if not math.isfinite(density):
                raise ValueError("Non-finite system prior density")
            rows.append([key, values[key], mean, std, density])
    return pd.DataFrame(rows, columns=fields).set_index("local")


def _presentation(text, symbols):
    """A single inert presentation call. Never let a trailing write hide in it."""
    from ._parser import Tokenizer

    text = text.strip()
    call = re.match(r"([A-Za-z_]\w*)\s*\(", text)
    if call:
        if call[1] not in {"figure", "subplot", "plot", "title", "datatomfile",
                           "prior_function", "posterior_function"}:
            return False
    else:
        call = re.match(r"(?:[a-zA-Z_]\w*|\[[^\]]+\])\s*=\s*([a-zA-Z_]\w*)\s*\(", text)
        if not call or call[1] not in {"figure", "cell2mat", "mh_optimal_bandwidth",
                                        "kernel_density_estimate"}:
            return False
        targets = set(re.findall(r"[a-zA-Z_]\w*", text.partition("=")[0]))
        if targets.intersection(symbols):
            return False
    args = Tokenizer(text[call.end()-1:], strict=True, host_transpose=True).tokenize()
    depth = 0
    for i, token in enumerate(args):
        if token.type == "LPAREN":
            if i and args[i-1].value not in {"length", "prior_function_results",
                                             "posterior_function_results", "density"}:
                return False
            depth += 1
        elif token.type == "RPAREN":
            depth -= 1
            if not depth:
                return [t.type for t in args[i+1:]] in (["EOF"], ["SEMI", "EOF"])
        elif token.type == "ASSIGN" and not (
            call[1] in {"prior_function", "posterior_function"} and args[i-1].value == "function"
        ):
            return False
    return False


def observed_windows(path: Path, data: ObservationBinding, params, defines, system_priors) -> WindowStudy:
    """Use the structural prefix and declared sample positions only.

    Each window starts from the stationary distribution of the observed system.
    The system restrictions are separate prior factors. They are not likelihood
    contributions, independent parameter priors or posterior estimates.
    """
    from .inspection import inspect_mod
    from ._observed import observed
    from ._ordered_forecast import _sample
    from ._theoretical import theoretical

    if not isinstance(data, ObservationBinding):
        raise ValueError("Use pm.dynare.bind to identify the observed datafile and units")
    report = inspect_mod(path, ordered=True, defines=defines)
    if report.coverage != "complete" or report.entry_point != "execute_mod_commands":
        raise ValueError("Window studies require complete inspection of the ordinary program")
    commands = [s for s in report.statements if s.category == "command"]
    first = next((s for s in commands if s.name == "stoch_simul"), None)
    estimates = [s for s in commands if s.name == "estimation"]
    declarations = [s for s in report.statements if s.name == "varobs" and s.category == "declaration"]
    if (first is None or not estimates or len(declarations) != 1
            or first.index >= estimates[0].index or declarations[0].index >= estimates[0].index):
        raise ValueError("Expected a structural stoch_simul and one varobs before estimation")
    varobs = getattr(report, "_varobs", ())
    frame = data.resolve(estimates, varobs)
    omitted: list[str] = []
    # Only presentation and summary operations can separate scored windows.
    # Unknown scripts could change a parameter, sample, trend or observable.
    symbols = set(getattr(report, "_model_symbols", ())) | {data.name, "M_", "options_", "oo_"}
    for s in report.statements:
        if s.index <= first.index or s.category in {"comment", "macro directive"}:
            continue
        if s.index < estimates[-1].index and s.category == "external/script statement":
            if not _presentation(s.excerpt, symbols):
                raise ValueError(f"Cannot verify fixed calibration across {s.name} at line {s.location.line}")
        if s.index < estimates[-1].index and (
            s.category in {"setting", "option assignment"} or str(s.name).startswith("options_")
        ):
            raise ValueError(f"Cannot verify fixed window options across {s.name} at line {s.location.line}")
        if s.index < estimates[-1].index and s.category == "command" and s.name != "estimation":
            raise ValueError("Only estimation commands may follow the structural solution before the last window")
        if s.category == "calibration assignment" or (
            s.category == "declaration" and s.name not in {"varobs", "estimated_params"}
        ):
            raise ValueError("A window comparison requires a fixed calibration and model")
        if s.name == "varobs" and s.category == "declaration":
            continue
        loc = f"{s.location.source}:{s.location.line}"
        if s.name == "estimation" and s.category == "command":
            skipped = sorted(set(s.options) - {"datafile", "first_obs", "nobs", "presample"})
            omitted.append(f"{loc} estimation omitted. Only sample positions used. "
                           f"Other options: {', '.join(skipped) or 'none'}.")
        else:
            omitted.append(f"{loc} {s.name} omitted.")
    selected = []
    opts: dict[str, Any] = {"first_obs": 1, "nobs": None, "presample": 0}
    ignored = {"datafile", "diffuse_filter", "mode_compute", "mh_replic", "mh_nblocks",
               "mh_jscale", "mh_drop", "nograph", "nodisplay", "nodiagnostic", "silent_optimizer",
               "cova_compute", "plot_priors", "order", "lik_init", "mode_check",
               "mode_file", "posterior_sampling_method", "sampler", "harvey_scale_factor",
               "prefilter", "xls_range", "xls_sheet"}
    for s in estimates:
        unsupported = set(s.options) - set(opts) - ignored
        if unsupported:
            raise ValueError(f"Unsupported window options: {sorted(unsupported)}")
        # Dynare retains the preceding first_obs, nobs and presample when
        # omitted. Keep the dates but restart the filter for each comparison.
        for name in opts:
            if name not in s.options:
                continue
            val = s.options[name]
            if (type(val) not in (int, float) or not math.isfinite(val) or int(val) != val
                    or val < (0 if name == "presample" else 1)):
                raise ValueError(f"{name} must be a valid literal row count")
            opts[name] = int(val)
        selected.append((_sample(frame, varobs, opts), int(opts["presample"])))
    study = theoretical(path, params=params, defines=defines, data=None, order=1)
    if study.source_hashes != report.source_hashes:
        raise ValueError("Model sources changed between inspection and solution")
    restrictions = _restrictions(study.solution, system_priors)
    rows, scores = [], []
    for s, (window, burn) in zip(estimates, selected):
        calibrated = observed(study, window, allow_single=True)
        contributions = calibrated.contributions.iloc[burn:].copy()
        scores.append(contributions)
        rows.append(dict(source=s.location.source, line=s.location.line,
                         first=window.index[0], last=window.index[-1], nobs=len(window),
                         presample=burn, scored=len(contributions), loglik=float(contributions.sum())))
    warnings = ("Fixed calibration and stationary observed-state initialization for each window. "
                "No posterior fit, sampling, diffuse initialization or host scripts.",
                f"Caller observations replace datafile={data.name!r}.")
    return WindowStudy(pd.DataFrame(rows), tuple(scores), restrictions, data.metadata,
                       study.source_hashes, dict(study.solution._params), dict(defines or {}),
                       (*study.omissions, *warnings, *omitted))
