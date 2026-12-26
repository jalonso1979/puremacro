"""Replay trusted normalized Dynare perturbation experiments (orders 1, 2, and 3) in Python."""

from __future__ import annotations
from puremacro.core.results import _TabularResultMixin

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import hashlib
from importlib.resources import files
import io
import json
import math
from pathlib import Path
import re
from typing import Any
import zipfile

import numpy as np
import pandas as pd

from ._irf_reference import _unique
from .inspection import _STATIC_COMMANDS
from .model import read_mod

_FIRST = {"ghx": "x", "ghu": "u"}
_SECOND = {"ghx": "x", "ghu": "u", "ghxx": "xx", "ghxu": "xu", "ghuu": "uu", "ghs2": ""}
_THIRD = {
    "ghxxx": "xxx",
    "ghxxu": "xxu",
    "ghxuu": "xuu",
    "ghuuu": "uuu",
    "ghxss": "x",
    "ghuss": "u",
}


@dataclass(frozen=True)
class DynareReplayResult(_TabularResultMixin):
    """Elementwise checks, zero-based dates and named derivative axes."""

    case: str
    status: str
    metadata: dict[str, Any]
    checks: dict[str, dict[str, Any]]
    moments: dict[str, dict[str, float]]
    error: str | None = None

    @property
    def passed(self) -> bool:
        """True only if all checks passed."""
        return self.status == "PASS"

    def to_frame(self) -> pd.DataFrame:
        """One row per checked quantity, with the first discrepancy if any."""
        return pd.DataFrame.from_dict(self.checks, orient="index").rename_axis("quantity")

    def moment_frame(self) -> pd.DataFrame:
        """Matched sample means, standard deviations and own lag-one covariances in levels."""
        return pd.DataFrame.from_dict(self.moments, orient="index").rename_axis("variable")

    def to_json(self) -> str:
        """Portable report including input hashes, tolerances and named errors."""
        return json.dumps(asdict(self), allow_nan=False, indent=2)

    def summary(self) -> str:
        """Show failed checks first, including the first differing named element."""
        title = f"{self.case} {self.status}"
        if self.error is not None:
            return f"{title}\n{self.error}"
        lines = [
            f"{title} | Dynare {self.metadata['dynare_version']} | "
            f"{len(self.checks)} checks | {self.metadata['periods']} periods"
        ]
        for name, row in sorted(self.checks.items(), key=lambda pair: pair[1]["status"]):
            lines.append(f"{name} {row['status']}  max |error| = {row['max_abs_error']:.4g}")
            if row["first_difference"]:
                lines.append("  " + json.dumps(row["first_difference"], ensure_ascii=False))
        return "\n".join(lines)


class _DictArchive:
    """Uniform wrapper allowing JSON or MAT payloads to mimic an opened `.npz` archive."""

    def __init__(self, mapping: Mapping[str, Any]):
        self._data: dict[str, np.ndarray] = {}
        for k, v in mapping.items():
            if k in ("variable_names", "state_names", "shock_names"):
                self._data[k] = np.asarray(v, dtype="U")
            else:
                self._data[k] = np.asarray(v)
        self.files = list(self._data.keys())

    def __getitem__(self, key: str) -> np.ndarray:
        return self._data[key]


def _inputs(
    case: str, directory: str | Path | None
) -> tuple[dict[str, Any], str, Path | None, np.ndarray, bytes, str]:
    """Read each input once, including when using package resources."""
    match = re.fullmatch(r"([a-zA-Z0-9_]+)_order([123])", case)
    if not match:
        raise ValueError("Use a case name such as rbc_order3. Orders 1, 2, and 3 are supported.")
    stem, order = match.groups()
    root = (
        files("puremacro.dsge").joinpath("_references").joinpath("dynare_live")
        if directory is None
        else Path(directory)
    )
    manifest = root.joinpath("manifest.json").read_bytes()
    data = json.loads(manifest.decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(data, dict) or not isinstance(data.get("cases"), dict):
        raise ValueError("Expected a normalized Dynare manifest with named cases")
    if case not in data["cases"]:
        raise ValueError(f"Unknown case {case}. Available cases: {', '.join(data['cases'])}")
    info = data["cases"][case]
    if (
        not isinstance(info, dict)
        or type(info.get("order")) is not int
        or info["order"] != int(order)
        or info.get("model") != stem + ".mod"
    ):
        raise ValueError("Case name, order and model filename must agree")
    periods, burn = data.get("periods"), data.get("burn")
    if type(periods) is not int or type(burn) is not int or not 0 <= burn <= periods - 3:
        raise ValueError("Expected integer periods and burn with at least three observations retained")

    raw_mat_sha = info.get("raw_mat_sha256")
    if raw_mat_sha is not None and (
        not isinstance(raw_mat_sha, str) or not re.fullmatch(r"[a-f0-9]{64}", raw_mat_sha)
    ):
        raise ValueError("Expected a valid 64-hex raw_mat_sha256 when provided")

    meta: dict[str, Any] = {
        key: info[key]
        for key in (
            "order",
            "model",
            "dynare_version",
            "matlab_version",
            "model_sha256",
            "innovations_sha256",
            "reference_sha256",
        )
    }
    meta["raw_mat_sha256"] = raw_mat_sha
    if "defines" in info and isinstance(info["defines"], dict):
        meta["defines"] = dict(info["defines"])
    meta.update(
        run_id=data["run_id"],
        periods=periods,
        burn=burn,
        manifest_sha256=hashlib.sha256(manifest).hexdigest(),
    )
    for key in ("run_id", "dynare_version", "matlab_version"):
        if not isinstance(meta[key], str) or not meta[key].strip():
            raise ValueError(f"Missing provenance field {key}")

    def checked(key: str, name: str) -> bytes:
        blob = root.joinpath(name).read_bytes()
        if hashlib.sha256(blob).hexdigest() != meta[key + "_sha256"]:
            raise ValueError(f"{name} SHA-256 mismatch. Restore the matching export or regenerate it.")
        return blob

    ref_filename = str(info.get("reference_file", case + ".npz"))
    ref_ext = Path(ref_filename).suffix.lower()
    if ref_ext not in {".npz", ".json", ".mat"}:
        raise ValueError(f"Unsupported reference format {ref_ext!r}; expected .npz, .json, or .mat")

    source = checked("model", stem + ".mod").decode("utf-8")
    csv = checked("innovations", stem + "_innovations.csv")
    base_dir = Path(directory).resolve() if directory is not None else None
    return (
        meta,
        source,
        base_dir,
        np.loadtxt(io.BytesIO(csv), delimiter=",", ndmin=2),
        checked("reference", ref_filename),
        ref_ext,
    )


def _names(archive: Any, key: str) -> list[str]:
    value = np.asarray(archive[key])
    if value.ndim != 1 or value.dtype.kind not in ("U", "S", "O") or not value.size:
        raise ValueError(f"Expected a nonempty vector of {key}")
    names = [str(x) for x in value.tolist()]
    if len(set(names)) != len(names) or any(not name.strip() for name in names):
        raise ValueError(f"Duplicate or empty {key} in the Dynare export")
    return names


def _numeric(name: str, values: Any, shape: tuple[int, ...]) -> np.ndarray:
    a = np.asarray(values)
    if a.shape != shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"{name} must contain finite real values of shape {shape}, got {a.shape}")
    return a.astype(float, copy=False)


def _permutation(own: Any, reference: list[str], axis: str) -> list[int]:
    if len(own) != len(reference) or set(own) != set(reference):
        raise ValueError(f"{axis} mismatch. PureMacro has {list(own)}, Dynare has {reference}")
    return [list(own).index(name) for name in reference]


def _moments(path: np.ndarray) -> dict[str, np.ndarray]:
    current, previous = path[1:], path[:-1]
    lagged = (current - current.mean(0)).T @ (previous - previous.mean(0)) / (len(current) - 1)
    return {
        "sample_mean": path.mean(0),
        "sample_covariance": np.atleast_2d(np.cov(path.T)),
        "sample_lag1_covariance": lagged,
    }


def _rules_for_order(order: int) -> dict[str, str]:
    if order == 1:
        return dict(_FIRST)
    if order == 2:
        return dict(_SECOND)
    return {**_SECOND, **_THIRD}


def _compare(
    meta: dict[str, Any],
    source: str,
    base_dir: Path | None,
    csv: np.ndarray,
    ref: Any,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, float]]]:
    order = int(meta["order"])
    rules = _rules_for_order(order)
    required = {
        "variable_names",
        "state_names",
        "shock_names",
        "innovations",
        "ys",
        "shock_cov",
        "path",
        *rules,
    }
    if len(ref.files) != len(set(ref.files)) or set(ref.files) != required:
        raise ValueError(
            f"Expected one copy of each field for order {order}. "
            f"Missing {sorted(required - set(ref.files))}, extra {sorted(set(ref.files) - required)}"
        )
    variables, states, shocks = (_names(ref, k) for k in ("variable_names", "state_names", "shock_names"))
    n, periods, burn = len(variables), meta["periods"], meta["burn"]
    eps = _numeric("innovations", ref["innovations"], (periods, len(shocks)))
    if csv.shape != eps.shape or not np.allclose(csv, eps, atol=0, rtol=1e-15):
        raise ValueError("Exported innovations disagree with the CSV. Check shock ordering and units.")
    expected_path = _numeric("path", ref["path"], (periods, n))
    if ";" not in source:
        raise ValueError("Expected valid .mod source statements")

    defines = meta.get("defines")
    expanded_src = source
    if ("@#" in source or "@{" in source) or defines:
        from ._mod_text import _preprocess_with_provenance

        eff_base_dir: Any = base_dir
        expanded_src, _ = _preprocess_with_provenance(
            source,
            source=str(meta.get("model", "<replay.mod>")),
            base_dir=eff_base_dir,
            defines=defines,
        )

    model = read_mod(expanded_src)
    report = model._ordered_inspection
    if report.exit_code:
        raise ValueError("Model failed compatibility inspection:\n" + report.summary())
    cmds = [s for s in report.statements if s.category == "command"]
    for cmd in cmds:
        if cmd.name in _STATIC_COMMANDS:
            continue
        if cmd.name == "stoch_simul" and int(cmd.effective_options.get("order", 1)) == order:
            continue
        raise ValueError(
            f"Incompatible command {cmd.name!r} (options={cmd.effective_options}) in order-{order} replay model"
        )

    sol = model.solve(order=order)
    dr = sol.decision_rules()
    sol_shocks = getattr(sol, "shock_names", None) or getattr(sol, "shocks", None) or dr.shock_names
    sol_cov = (
        getattr(sol, "shock_cov", None)
        if getattr(sol, "shock_cov", None) is not None
        else (model.shock_cov if model.shock_cov is not None else np.eye(len(sol_shocks)))
    )

    rows = _permutation(dr.variable_names, variables, "variables")
    ix = _permutation(dr.state_variables, states, "states")
    iu = _permutation(sol_shocks, shocks, "shocks")
    axes = {"x": (states, ix), "u": (shocks, iu)}
    meta.update(variables=variables, states=states, shocks=shocks)
    checks: dict[str, dict[str, Any]] = {}

    def check(name: str, actual: Any, expected: Any, **labels: Any) -> None:
        shape = tuple(len(axis) for axis in labels.values())
        got = _numeric(f"PureMacro {name}", actual, shape)
        want = _numeric(f"Dynare {name}", expected, shape)
        diff = np.abs(got - want)
        limit = meta["atol"] + meta["rtol"] * np.abs(want)
        bad = diff > limit
        first = None
        if bad.any():
            index = np.unravel_index(bad.argmax(), shape)
            first = {key: axis[i] for (key, axis), i in zip(labels.items(), index)}
            first.update(
                puremacro=float(got[index]),
                dynare=float(want[index]),
                abs_error=float(diff[index]),
                allowed=float(limit[index]),
            )
        checks[name] = dict(
            status="FAIL" if first else "PASS",
            elements=int(got.size),
            max_abs_error=float(diff.max()),
            first_difference=first,
        )

    check("ys", np.asarray(dr.ys)[rows], ref["ys"], variable=variables)
    check(
        "shock_cov",
        np.asarray(sol_cov)[np.ix_(iu, iu)],
        ref["shock_cov"],
        shock=shocks,
        other_shock=shocks,
    )
    for field, dims in rules.items():
        shape = (n, *(len(axes[d][0]) for d in dims))
        block = np.asarray(getattr(dr, field)).reshape(shape)
        target = _numeric(field, ref[field], (n, math.prod(shape[1:]))).reshape(shape)
        block = block[np.ix_(rows, *(axes[d][1] for d in dims))]
        labels = {
            ("state" if d == "x" else "shock") + f"_{j + 1}": axes[d][0]
            for j, d in enumerate(dims)
        }
        check(field, block, target, variable=variables, **labels)

    ordered_eps = eps[:, np.argsort(iu)]
    if order == 1:
        # Linear simulation y_t = ys + ghx * (x_{t-1} - xs) + ghu * u_t
        ghx_mat = dr.ghx.loc[variables, states].to_numpy(dtype=float)
        ghu_mat = dr.ghu.loc[variables, shocks].to_numpy(dtype=float)
        state_in_var = [variables.index(s) for s in states]
        dev_path = np.zeros((periods, n), dtype=float)
        x_prev = np.zeros(len(states), dtype=float)
        for t in range(periods):
            dev_path[t] = ghx_mat @ x_prev + ghu_mat @ eps[t]
            x_prev = dev_path[t, state_in_var]
        path = dev_path + dr.ys.loc[variables].to_numpy(dtype=float)
    else:
        sim = sol.simulate(periods=periods, burn=0, shocks=ordered_eps)
        path = (
            pd.concat([sim.states, sim.controls], axis=1)[variables].to_numpy()
            + dr.ys.loc[variables].to_numpy()
        )
    check("simulation_path", path, expected_path, period=range(periods), variable=variables)
    actual_moments = _moments(path[burn:])
    reference_moments = _moments(expected_path[burn:])
    for field, expected in reference_moments.items():
        label = "lagged_variable" if field == "sample_lag1_covariance" else "other_variable"
        check(
            field,
            actual_moments[field],
            expected,
            variable=variables,
            **({label: variables} if expected.ndim == 2 else {}),
        )

    moments: dict[str, dict[str, float]] = {v: {} for v in variables}
    for label, values in (("puremacro", actual_moments), ("dynare", reference_moments)):
        for j, v in enumerate(variables):
            moments[v][label + "_mean"] = float(values["sample_mean"][j])
            moments[v][label + "_sd"] = math.sqrt(float(values["sample_covariance"][j, j]))
            moments[v][label + "_lag1_cov"] = float(values["sample_lag1_covariance"][j, j])
    return checks, moments


def _open_reference_archive(archive_bytes: bytes, ref_ext: str) -> Any:
    if ref_ext == ".json":
        doc = json.loads(archive_bytes.decode("utf-8"), object_pairs_hook=_unique)
        if not isinstance(doc, Mapping):
            raise ValueError("Expected JSON object reference payload")
        return _DictArchive(doc)
    if ref_ext == ".mat":
        from scipy.io import loadmat

        loaded = loadmat(io.BytesIO(archive_bytes), squeeze_me=True, struct_as_record=False)
        clean = {k: v for k, v in loaded.items() if not k.startswith("__")}
        return _DictArchive(clean)
    if not zipfile.is_zipfile(io.BytesIO(archive_bytes)):
        raise ValueError("Expected a normalized .npz archive")
    return np.load(io.BytesIO(archive_bytes), allow_pickle=False)


def replay_dynare(
    case: str,
    *,
    directory: str | Path | None = None,
    atol: float = 1e-10,
    rtol: float = 1e-9,
) -> DynareReplayResult:
    """Re-solve an order-1/2/3 model and replay an independent Dynare export."""
    if not isinstance(case, str):
        raise TypeError("case must be a string")
    for value in (atol, rtol):
        if isinstance(value, bool) or not math.isfinite(value) or value < 0:
            raise ValueError("atol and rtol must be finite and nonnegative")
    meta: dict[str, Any] = {}
    try:
        meta, source, base_dir, csv, archive_bytes, ref_ext = _inputs(case, directory)
        meta.update(atol=float(atol), rtol=float(rtol))
        ref_obj = _open_reference_archive(archive_bytes, ref_ext)
        try:
            with np.errstate(over="raise", invalid="raise"):
                checks, moments = _compare(meta, source, base_dir, csv, ref_obj)
        finally:
            if hasattr(ref_obj, "close"):
                ref_obj.close()
        status = "PASS" if all(v["status"] == "PASS" for v in checks.values()) else "FAIL"
        return DynareReplayResult(case, status, meta, checks, moments)
    except (
        OSError,
        KeyError,
        TypeError,
        ValueError,
        ArithmeticError,
        RuntimeError,
        EOFError,
        zipfile.BadZipFile,
        np.linalg.LinAlgError,
    ) as exc:
        return DynareReplayResult(case, "UNAVAILABLE", meta, {}, {}, str(exc))
