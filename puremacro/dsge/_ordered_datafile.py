"""Explicit access to observed data for native Dynare estimation programs."""
from __future__ import annotations

import csv
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


class DataSchemaError(ValueError):
    """Raised when estimation data is missing required observables or violates schema."""


_SUPPORTED_SUFFIXES = {"", ".csv", ".mat", ".m", ".json", ".npz"}
_RESOLVE_CANDIDATE_EXTS = (".csv", ".mat", ".m", ".json", ".npz", ".xlsx", ".xls")


def _datafile_name(name):
    # Windows paths beginning with / are rooted even without a drive.
    # Joining them would discard the supplied observation directory.
    if (not isinstance(name, str) or not re.fullmatch(r"[\w./ -]+", name)
            or Path(name).anchor or not re.search(r"[\w-]", Path(name).stem)
            or Path(name).suffix.lower() not in _SUPPORTED_SUFFIXES
            or name.lower().endswith("_results.mat")):
        raise ValueError(
            "datafile requires a relative observation filename "
            "(CSV, JSON, NPZ, numeric MAT, literal .m or stem)"
        )
    return name


def _resolve_datafile(root: Path, base: Path, name: str):
    root = root.resolve(strict=True)
    target = base / name
    # Resolve the directory before looking for sibling candidates. Never
    # select a different format silently for an ambiguous bare datafile.
    if not root.is_dir() or not target.parent.resolve(strict=True).is_relative_to(root):
        raise ValueError("datafile must be within the supplied data directory")
    if not target.suffix:
        matches = [target.with_suffix(ext) for ext in _RESOLVE_CANDIDATE_EXTS
                   if target.with_suffix(ext).exists()]
        if len(matches) != 1:
            raise ValueError(
                "datafile stem must identify one file. Specify .csv, .json, .npz, .mat or .m explicitly."
            )
        target = matches[0]
    path = target.resolve(strict=True)
    suffix = path.suffix.lower()
    if (not path.is_relative_to(root) or suffix not in {".csv", ".mat", ".m", ".json", ".npz"}
            or suffix != target.suffix.lower() or path.name.lower().endswith("_results.mat")):
        raise ValueError(
            "datafile must resolve to a CSV, JSON, NPZ, literal .m or numeric MAT within the supplied data directory"
        )
    if not path.is_file():
        raise ValueError("datafile must be a regular observation file")
    return path


def _csv_frame(raw):
    text = raw.decode("utf-8-sig")
    rows = csv.reader(StringIO(text), strict=True)
    header = next(rows, [])
    if (not header or len(header) != len(set(header)) or any(not k for k in header)
            or "\x00" in text or any(len(row) != len(header) for row in rows)):
        raise ValueError("datafile requires distinct headers and a complete row for each date")
    frame = pd.read_csv(BytesIO(raw), encoding="utf-8-sig", skip_blank_lines=False)
    if header[0].lower() == "date":
        frame = frame.set_index(header[0])
    return frame


def _mat_frame(raw, varobs):
    """Read only numeric observation vectors, never a results workspace."""
    from scipy.io import loadmat, whosmat

    try:
        entries = whosmat(BytesIO(raw))
    except Exception as exc:
        raise ValueError("datafile requires a readable MAT v4 or v5-family observation file") from exc
    numeric = {"single", "double", "int8", "uint8", "int16", "uint16",
               "int32", "uint32", "int64", "uint64"}
    names = [key for key, _, _ in entries]
    if (not varobs or len(set(names)) != len(names) or set(varobs) - set(names)
            or any(kind not in numeric for _, _, kind in entries)):
        raise ValueError("MAT observation file requires distinct numeric arrays and all varobs")
    sizes = set()
    for key, shape, _ in entries:
        if key in varobs:
            if len(shape) != 2 or min(shape) != 1:
                raise ValueError(f"MAT observable {key} must be a row or column vector")
            sizes.add(max(shape))
    if len(sizes) != 1:
        raise ValueError("MAT observable vectors must have equal lengths")
    try:
        content = loadmat(BytesIO(raw), variable_names=list(varobs))
    except Exception as exc:
        raise ValueError("cannot decode declared MAT observation vectors") from exc
    columns = {}
    for key in varobs:
        vector = np.asarray(content.get(key))
        if vector.dtype.kind not in "iuf" or vector.size not in sizes:
            raise ValueError(f"MAT observable {key} must be real and numeric")
        columns[key] = vector.reshape(-1)
    return pd.DataFrame(columns, index=pd.RangeIndex(1, sizes.pop() + 1, name="row"))


def _json_frame(raw: bytes, varobs: Sequence[str] = ()) -> pd.DataFrame:
    """Decode a JSON observation file (columnar mapping, row records, or split orient)."""
    try:
        payload = json.loads(raw.decode("utf-8-sig"))
    except Exception as exc:
        raise DataSchemaError(f"cannot decode JSON observation file: {exc}") from exc

    if isinstance(payload, Mapping):
        if {"columns", "data"}.issubset(payload.keys()):
            frame = pd.DataFrame(
                payload["data"],
                columns=list(payload["columns"]),
                index=payload.get("index"),
            )
        else:
            cols_dict: dict[str, Any] = {}
            date_idx = None
            for k, v in payload.items():
                if not isinstance(v, (list, tuple)):
                    continue
                if str(k).lower() in ("date", "dates", "period", "index") and str(k) not in varobs:
                    date_idx = list(v)
                else:
                    cols_dict[str(k)] = list(v)
            if not cols_dict:
                raise DataSchemaError("JSON observation mapping contains no array columns")
            lengths = {len(v) for v in cols_dict.values()}
            if len(lengths) != 1:
                raise DataSchemaError("JSON observable columns must have equal lengths")
            n_rows = lengths.pop()
            if date_idx is not None:
                if len(date_idx) != n_rows:
                    raise DataSchemaError("JSON date index length disagrees with observable columns")
                frame = pd.DataFrame(cols_dict, index=pd.Index(date_idx, name="date"))
            else:
                frame = pd.DataFrame(cols_dict, index=pd.RangeIndex(1, n_rows + 1, name="row"))
    elif isinstance(payload, list) and payload and all(isinstance(r, Mapping) for r in payload):
        frame = pd.DataFrame(payload)
        for cand in ("date", "Date", "DATE"):
            if cand in frame.columns and cand not in varobs:
                frame = frame.set_index(cand)
                break
        else:
            frame.index = pd.RangeIndex(1, len(frame) + 1, name="row")
    else:
        raise DataSchemaError("JSON datafile must be a column mapping or list of row records")

    if varobs:
        missing = sorted(set(varobs) - set(frame.columns))
        if missing:
            raise DataSchemaError(f"JSON observation file missing declared varobs: {missing}")
    return frame


def _npz_frame(raw: bytes, varobs: Sequence[str] = ()) -> pd.DataFrame:
    """Decode an NPZ observation archive strictly with `allow_pickle=False`."""
    try:
        archive = np.load(BytesIO(raw), allow_pickle=False)
    except Exception as exc:
        raise DataSchemaError(
            f"cannot load NPZ observation file (allow_pickle=False): {exc}"
        ) from exc

    with archive:
        keys = list(archive.files)
        if varobs:
            missing = sorted(set(varobs) - set(keys))
            if missing:
                raise DataSchemaError(f"NPZ observation file missing declared varobs: {missing}")
        target_keys = list(varobs) if varobs else [
            k for k in keys if k.lower() not in ("date", "dates", "index")
        ]
        if not target_keys:
            raise DataSchemaError("NPZ observation file contains no observable arrays")

        cols: dict[str, np.ndarray] = {}
        n_rows: int | None = None
        for k in target_keys:
            try:
                arr = np.asarray(archive[k])
            except Exception as exc:
                raise DataSchemaError(
                    f"cannot load NPZ observable {k!r} (allow_pickle=False): {exc}"
                ) from exc
            if arr.ndim == 2 and min(arr.shape) == 1:
                arr = arr.reshape(-1)
            if arr.ndim != 1 or arr.dtype.kind not in "iuf":
                raise DataSchemaError(f"NPZ observable {k!r} must be a 1-D real numeric vector")
            if n_rows is None:
                n_rows = int(arr.size)
            elif int(arr.size) != n_rows:
                raise DataSchemaError("NPZ observable vectors must have equal lengths")
            cols[k] = arr.astype(float, copy=False)

        assert n_rows is not None
        idx: pd.Index = pd.RangeIndex(1, n_rows + 1, name="row")
        for idx_key in ("date", "dates", "index"):
            if idx_key in keys and idx_key not in cols:
                try:
                    idx_arr = np.asarray(archive[idx_key]).reshape(-1)
                except Exception as exc:
                    raise DataSchemaError(
                        f"cannot load NPZ index {idx_key!r} (allow_pickle=False): {exc}"
                    ) from exc
                if idx_arr.size == n_rows:
                    idx = pd.Index(idx_arr.tolist(), name="date")
                break
        return pd.DataFrame(cols, index=idx)


def _load_datafile_bytes(path: Path, raw: bytes, varobs: Sequence[str]) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".m":
        from ._observed_matrix import matrix_frame
        return matrix_frame(raw, list(varobs))
    if suffix == ".mat":
        return _mat_frame(raw, varobs)
    if suffix == ".json":
        return _json_frame(raw, varobs)
    if suffix == ".npz":
        return _npz_frame(raw, varobs)
    frame = _csv_frame(raw)
    if varobs:
        missing = sorted(set(varobs) - set(frame.columns))
        if missing:
            raise DataSchemaError(f"CSV observation file missing declared varobs: {missing}")
    return frame


def _lookup_mapping_frame(
    mapping: Mapping[str, pd.DataFrame],
    datafile: str | None,
) -> tuple[str, pd.DataFrame]:
    if datafile is None:
        if len(mapping) == 1:
            k, v = next(iter(mapping.items()))
            return str(k), v
        raise DataSchemaError(
            "Multiple datasets supplied in mapping, but estimation omits datafile=..."
        )
    df_str = str(datafile)
    if df_str in mapping:
        return df_str, mapping[df_str]
    base_name = Path(df_str).name
    if base_name in mapping:
        return base_name, mapping[base_name]
    stem = Path(df_str).stem
    if stem in mapping:
        return stem, mapping[stem]
    for k, v in mapping.items():
        if Path(str(k)).stem == stem or Path(str(k)).name == base_name:
            return str(k), v
    raise DataSchemaError(
        f"datafile {df_str!r} not found in supplied data mapping; available: {sorted(map(str, mapping.keys()))}"
    )


def _read_estimation_data(
    root_or_options: Any,
    base: Path | None = None,
    statements: Any = None,
    varobs: Sequence[str] = (),
    *,
    mod_path: Path | None = None,
    data: Any = None,
):
    """Load observed data for ordered estimation commands.

    Supports both:
    1. Legacy 4-positional directory reader:
       ``_read_estimation_data(root: Path, base: Path, statements, varobs)``
       -> ``(pd.DataFrame | dict[str, pd.DataFrame], dict[str, str])``
    2. Stage-2 Contract C2 reader:
       ``_read_estimation_data(statement_options, *, mod_path=None, data=None, varobs=())``
       -> ``(pd.DataFrame, str)``
    """
    # Contract C2 dispatch: statement_options is a Mapping
    if isinstance(root_or_options, Mapping) and base is None and statements is None:
        opts = dict(root_or_options)
        datafile = opts.get("datafile")
        from ._binding import ObservationBinding

        if isinstance(data, pd.DataFrame):
            missing = sorted(set(varobs) - set(data.columns)) if varobs else []
            if missing:
                raise DataSchemaError(f"Supplied DataFrame missing declared varobs: {missing}")
            digest = hashlib.sha256(
                pd.util.hash_pandas_object(data, index=True).to_numpy().tobytes()
            ).hexdigest()
            return data.copy(), f"dataframe:{digest}"

        if isinstance(data, ObservationBinding):
            missing = sorted(set(varobs) - set(data._panel.columns)) if varobs else []
            if missing:
                raise DataSchemaError(f"ObservationBinding missing declared varobs: {missing}")
            return data._panel.loc[:, list(varobs)].copy() if varobs else data._panel.copy(), f"binding:{data.name}:{data.sha256}"

        if isinstance(data, Mapping):
            key, df = _lookup_mapping_frame(data, datafile)
            if not isinstance(df, pd.DataFrame):
                raise DataSchemaError(f"Mapping entry {key!r} must be a pandas DataFrame")
            missing = sorted(set(varobs) - set(df.columns)) if varobs else []
            if missing:
                raise DataSchemaError(f"Dataset {key!r} missing declared varobs: {missing}")
            digest = hashlib.sha256(
                pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes()
            ).hexdigest()
            return df.copy(), f"mapping:{key}:{digest}"

        base_dir = Path(mod_path).resolve().parent if mod_path is not None else Path.cwd()
        if isinstance(data, (str, Path)):
            p = Path(data)
            if p.is_file():
                raw = p.read_bytes()
                frame = _load_datafile_bytes(p, raw, varobs)
                return frame, str(p.resolve())
            root_dir = p
        else:
            if datafile is None:
                raise DataSchemaError("estimation requires data=... or datafile=...")
            root_dir = base_dir

        name = _datafile_name(datafile)
        path = _resolve_datafile(root_dir, base_dir if root_dir == base_dir or base_dir.resolve().is_relative_to(root_dir.resolve()) else root_dir, name)
        raw = path.read_bytes()
        frame = _load_datafile_bytes(path, raw, varobs)
        return frame, str(path)

    # Legacy 4-arg directory reader: _read_estimation_data(root, base, statements, varobs)
    root = Path(root_or_options)
    assert base is not None
    estimates = [s for s in statements if s.category == "command" and s.name == "estimation"]
    if not estimates:
        raise ValueError("a data directory requires an ordered estimation(datafile=...) command")

    # Inherit datafile across sequential estimation commands (Dynare semantics)
    file_names: list[str] = []
    active_df: str | None = None
    for est in estimates:
        df_opt = est.effective_options.get("datafile") or est.options.get("datafile")
        if df_opt is not None:
            active_df = _datafile_name(df_opt)
        if active_df is None:
            raise ValueError("a data directory requires an ordered estimation(datafile=...) command")
        if active_df not in file_names:
            file_names.append(active_df)

    frames_by_name: dict[str, pd.DataFrame] = {}
    hashes: dict[str, str] = {}
    for name in file_names:
        try:
            path = _resolve_datafile(root, base, name)
            raw = path.read_bytes()
            frame = _load_datafile_bytes(path, raw, varobs)
        except DataSchemaError:
            raise
        except (OSError, RuntimeError, csv.Error, UnicodeError) as exc:
            raise ValueError(f"cannot read estimation datafile {name!r}: {exc}") from exc
        frames_by_name[name] = frame
        hashes[str(path)] = hashlib.sha256(raw).hexdigest()

    if len(frames_by_name) == 1:
        return next(iter(frames_by_name.values())), hashes
    return frames_by_name, hashes


__all__ = [
    "DataSchemaError",
    "_datafile_name",
    "_resolve_datafile",
    "_read_estimation_data",
]
