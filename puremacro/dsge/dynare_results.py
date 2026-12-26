"""Bridge from Dynare ``oo_`` results structures and offline reference bundles to NumPy/pandas.

Consumes Dynare ``oo_`` / ``M_`` dictionaries as well as pure-Python offline reference
bundles (``.json``, ``.npz`` with ``allow_pickle=False``, and numeric MATLAB v5 ``.mat``
via lazy ``scipy.io.loadmat``) across perturbation orders 1, 2, and 3 without any
external MATLAB or Octave dependency.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import pandas as pd

from ._results import Dynare2ndDR, DynareDR

if TYPE_CHECKING:
    from .pruning import Dynare3rdDR


_PATH_INPUT_REMOVED = (
    "Reading MATLAB .mat files was removed in puremacro 4.0.0: the package no "
    "longer depends on MATLAB or on any file format it owns. Load the results "
    "yourself and pass the mapping, e.g. "
    "`scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)`."
)


@dataclass
class DynareIRF:
    ir: np.ndarray
    var_names: list[str]
    shock_names: list[str]
    horizon: int


@dataclass
class DynareFEVD:
    shares: np.ndarray
    var_names: list[str]
    shock_names: list[str]
    horizons: list[int]


def _to_plain_dict(obj: Any) -> Any:
    """Recursively convert scipy mat_struct or nested Mapping objects to plain dicts."""
    if hasattr(obj, "_fieldnames"):
        return {name: _to_plain_dict(getattr(obj, name)) for name in obj._fieldnames}
    if isinstance(obj, Mapping):
        return {k: _to_plain_dict(v) for k, v in obj.items()}
    return obj


def _normalize_loaded_mapping(raw_in: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize supported reference bundle layouts into ``{'oo_': ..., 'M_': ...}``."""
    raw = _to_plain_dict(dict(raw_in))
    if "oo_" in raw:
        return raw

    fmt = raw.get("format")
    if fmt == "puremacro.dynare.irf.v1":
        ss_map = raw.get("steady_state", {})
        irfs_map = raw.get("irfs", {})
        shock = str(raw.get("shock", "e"))
        v_names = list(ss_map.keys()) if isinstance(ss_map, Mapping) else []
        ys = np.array([float(ss_map[v]) for v in v_names], dtype=float)
        oo_irfs = {
            f"{v}_{shock}": np.asarray(vals, dtype=float)
            for v, vals in (irfs_map.items() if isinstance(irfs_map, Mapping) else ())
        }
        return {
            "oo_": {"steady_state": ys, "irfs": oo_irfs},
            "M_": {"endo_names": np.array(v_names), "exo_names": np.array([shock])},
            "__meta__": {
                "format": fmt,
                "dynare_version": raw.get("dynare_version", ""),
                "order": raw.get("order", 1),
            },
            "__raw__": raw,
        }

    if fmt == "puremacro.dynare.parity.v1" or "dr" in raw:
        dr_part = dict(raw.get("dr", {})) if isinstance(raw.get("dr"), Mapping) else {}
        oo_part: dict[str, Any] = {"dr": dr_part}
        for key in ("steady_state", "mean", "var", "gamma_y", "autocorr", "irfs", "variance_decomposition_ME"):
            if key in raw and raw[key] is not None:
                oo_part[key] = raw[key]
        if "ys" in raw and "ys" not in dr_part:
            dr_part["ys"] = raw["ys"]
        M_part: dict[str, Any] = dict(raw.get("M_", {})) if isinstance(raw.get("M_"), Mapping) else {}
        for src_k, dst_k in (
            ("variable_names", "endo_names"),
            ("endo_names", "endo_names"),
            ("shock_names", "exo_names"),
            ("exo_names", "exo_names"),
        ):
            if src_k in raw and dst_k not in M_part:
                M_part[dst_k] = np.asarray(raw[src_k])
        if "state_names" in raw and "state_var" not in dr_part and "endo_names" in M_part:
            v_list = _extract_name_list(M_part["endo_names"])
            s_list = _extract_name_list(raw["state_names"])
            if all(s in v_list for s in s_list):
                dr_part["state_var"] = np.array([v_list.index(s) + 1 for s in s_list], dtype=int)
        if "shock_cov" in raw and "Sigma_e" not in M_part:
            M_part["Sigma_e"] = np.asarray(raw["shock_cov"], dtype=float)
        return {
            "oo_": oo_part,
            "M_": M_part,
            "__meta__": dict(raw.get("__meta__", {})) if isinstance(raw.get("__meta__"), Mapping) else {},
        }

    # Normalized dynare_live replay dict / npz layout (flat ghx, ghu, ys, variable_names, ...)
    if "ghx" in raw and "ghu" in raw:
        dr_keys = (
            "ghx", "ghu", "ghxx", "ghxu", "ghuu", "ghs2",
            "ghxxx", "ghxxu", "ghxuu", "ghuuu", "ghxss", "ghuss",
            "ys", "order_var", "state_var", "eigval",
        )
        dr_part = {k: raw[k] for k in dr_keys if k in raw and raw[k] is not None}
        oo_part = {"dr": dr_part}
        for k in ("steady_state", "mean", "var", "autocorr", "irfs"):
            if k in raw and raw[k] is not None:
                oo_part[k] = raw[k]
        M_part = {}
        v_list = _extract_name_list(raw.get("variable_names", raw.get("endo_names")))
        e_list = _extract_name_list(raw.get("shock_names", raw.get("exo_names")))
        s_list = _extract_name_list(raw.get("state_names"))
        if v_list:
            M_part["endo_names"] = np.array(v_list)
        if e_list:
            M_part["exo_names"] = np.array(e_list)
        if s_list and v_list and "state_var" not in dr_part and all(s in v_list for s in s_list):
            dr_part["state_var"] = np.array([v_list.index(s) + 1 for s in s_list], dtype=int)
        if "shock_cov" in raw:
            M_part["Sigma_e"] = np.asarray(raw["shock_cov"], dtype=float)
        elif "Sigma_e" in raw:
            M_part["Sigma_e"] = np.asarray(raw["Sigma_e"], dtype=float)
        return {"oo_": oo_part, "M_": M_part}

    return raw


def load_reference_payload(source: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Load a Dynare reference payload from an in-memory Mapping, ``.json``, ``.npz``, or ``.mat``.

    ``.npz`` archives are always loaded with ``allow_pickle=False``.
    ``.mat`` archives are loaded lazily via ``scipy.io.loadmat(..., squeeze_me=True, struct_as_record=False)``.
    """
    if isinstance(source, Mapping):
        return _normalize_loaded_mapping(source)
    if not isinstance(source, (str, Path)):
        raise TypeError(f"Expected a Mapping, str, or Path reference source, got {type(source).__name__}")

    path = Path(source).expanduser()
    suffix = path.suffix.lower()
    if suffix not in {".json", ".npz", ".mat"}:
        raise ValueError(f"Unsupported reference bundle extension {suffix!r}; expected .json, .npz, or .mat")
    if not path.is_file():
        raise FileNotFoundError(f"Reference bundle not found: {path}")

    if suffix == ".json":
        doc = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(doc, Mapping):
            raise ValueError("JSON reference bundle must be a JSON object")
        return _normalize_loaded_mapping(doc)

    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            files = list(archive.files)
            meta: dict[str, Any] = {}
            if "__meta__" in archive:
                meta_arr = archive["__meta__"]
                meta_str = str(meta_arr.item() if meta_arr.ndim == 0 else meta_arr.ravel()[0])
                parsed_meta = json.loads(meta_str)
                if isinstance(parsed_meta, Mapping):
                    meta = dict(parsed_meta)

            has_prefixed = any(k.startswith(("dr.", "irfs.", "oo_.", "M_.")) for k in files)
            if not has_prefixed:
                flat = {k: archive[k] for k in files if k != "__meta__"}
                if meta:
                    flat["__meta__"] = meta
                return _normalize_loaded_mapping(flat)

            dr_dict: dict[str, Any] = {}
            irfs_dict: dict[str, Any] = {}
            oo_dict: dict[str, Any] = {"dr": dr_dict}
            M_dict: dict[str, Any] = {}
            for key in files:
                if key == "__meta__":
                    continue
                arr = archive[key]
                if key.startswith("dr."):
                    dr_dict[key[3:]] = arr
                elif key.startswith("oo_.dr."):
                    dr_dict[key[7:]] = arr
                elif key.startswith("irfs."):
                    irfs_dict[key[5:]] = arr
                elif key.startswith("oo_.irfs."):
                    irfs_dict[key[9:]] = arr
                elif key.startswith("oo_."):
                    oo_dict[key[4:]] = arr
                elif key.startswith("M_."):
                    M_dict[key[3:]] = arr
                elif key in ("steady_state", "mean", "var", "gamma_y", "autocorr"):
                    oo_dict[key] = arr
                elif key in ("ys", "order_var", "state_var", "eigval"):
                    dr_dict[key] = arr
                elif key in ("endo_names", "exo_names", "Sigma_e"):
                    M_dict[key] = arr
                elif key == "variable_names":
                    M_dict["endo_names"] = arr
                elif key == "shock_names":
                    M_dict["exo_names"] = arr
                elif key == "shock_cov":
                    M_dict["Sigma_e"] = arr
                elif key == "state_names":
                    meta.setdefault("state_names", _extract_name_list(arr))
            if irfs_dict:
                oo_dict["irfs"] = irfs_dict
            for m_key in ("endo_names", "exo_names"):
                if m_key not in M_dict and m_key in meta:
                    M_dict[m_key] = np.array(meta[m_key])
            if "variable_names" in meta and "endo_names" not in M_dict:
                M_dict["endo_names"] = np.array(meta["variable_names"])
            if "shock_names" in meta and "exo_names" not in M_dict:
                M_dict["exo_names"] = np.array(meta["shock_names"])
            if "state_names" in meta and "state_var" not in dr_dict and "endo_names" in M_dict:
                v_list = _extract_name_list(M_dict["endo_names"])
                s_list = [str(s) for s in meta["state_names"]]
                if all(s in v_list for s in s_list):
                    dr_dict["state_var"] = np.array([v_list.index(s) + 1 for s in s_list], dtype=int)
            return {"oo_": oo_dict, "M_": M_dict, "__meta__": meta}

    # .mat via lazy scipy.io.loadmat (keeps scipy.io unimported on cold startup)
    from scipy.io import loadmat

    loaded = loadmat(str(path), squeeze_me=True, struct_as_record=False)
    return _normalize_loaded_mapping(_to_plain_dict(loaded))


def load_reference_bundle(
    source: Mapping[str, Any] | str | Path,
    *,
    order: int | None = None,
) -> dict[str, Any]:
    """Load an offline Dynare reference bundle and optionally extract ``oo_.dr`` at ``order``."""
    raw = load_reference_payload(source)
    if order is not None:
        raw = dict(raw)
        raw["dr"] = load_dynare_dr(raw, order=order)
    return raw


def export_reference_bundle(
    dr_or_solution: Any,
    path: str | Path | None = None,
    *,
    order: int | None = None,
    irf_periods: int = 0,
    moments: Any = None,
    irfs: Mapping[str, Any] | None = None,
    shock_cov: np.ndarray | None = None,
    dynare_version: str = "puremacro-native",
) -> dict[str, Any]:
    """Serialize a decision rule or solved DSGE object into a portable reference bundle.

    When ``path`` ends with ``.json``, ``.npz`` (compressed, pickle-free), or ``.mat``
    (lazy ``scipy.io.savemat``), writes the bundle to disk and returns the normalized
    ``{'oo_': ..., 'M_': ...}`` dictionary.
    """
    if order is not None and order not in (1, 2, 3):
        raise ValueError(f"order must be 1, 2, or 3, got {order!r}")
    dr = dr_or_solution.decision_rules() if hasattr(dr_or_solution, "decision_rules") else dr_or_solution
    v_names = list(dr.variable_names)
    s_names = list(dr.state_variables)
    e_names = list(dr.shock_names)
    state_var = np.array([v_names.index(s) + 1 for s in s_names], dtype=int)
    order_var = np.arange(1, len(v_names) + 1, dtype=int)

    inferred_order = order
    if inferred_order is None:
        if hasattr(dr, "ghxxx") and getattr(dr, "ghxxx") is not None:
            inferred_order = 3
        elif hasattr(dr, "ghxx") and getattr(dr, "ghxx") is not None:
            inferred_order = 2
        else:
            inferred_order = 1

    dr_dict: dict[str, Any] = {
        "ghx": np.asarray(dr.ghx, dtype=float),
        "ghu": np.asarray(dr.ghu, dtype=float),
        "ys": np.asarray(dr.ys, dtype=float),
        "state_var": state_var,
        "order_var": order_var,
    }
    opt_fields: tuple[str, ...] = ()
    if inferred_order >= 2:
        opt_fields = ("ghxx", "ghxu", "ghuu", "ghs2")
    if inferred_order == 3:
        opt_fields = opt_fields + ("ghxxx", "ghxxu", "ghxuu", "ghuuu", "ghxss", "ghuss")
    for opt_field in opt_fields:
        if hasattr(dr, opt_field) and getattr(dr, opt_field) is not None:
            dr_dict[opt_field] = np.asarray(getattr(dr, opt_field), dtype=float)

    if moments is None and hasattr(dr_or_solution, "theoretical_moments"):
        try:
            moments = (
                dr_or_solution.theoretical_moments(ar=5)
                if inferred_order == 1
                else dr_or_solution.theoretical_moments(lags=5)
            )
        except TypeError:
            moments = dr_or_solution.theoretical_moments()

    if irfs is None and irf_periods > 0:
        if hasattr(dr_or_solution, "stoch_simul"):
            sim_out = dr_or_solution.stoch_simul(irf=irf_periods, periods=0)
            if getattr(sim_out, "irfs", None):
                irfs = {str(k): np.asarray(v, dtype=float) for k, v in sim_out.irfs.items()}
        elif hasattr(dr_or_solution, "girf"):
            built_irfs: dict[str, np.ndarray] = {}
            cov_m = getattr(dr_or_solution, "shock_cov", None)
            for idx_e, shk in enumerate(e_names):
                sd_e = float(np.sqrt(cov_m[idx_e, idx_e])) if cov_m is not None else 1.0
                irf_df = dr_or_solution.girf(shock=shk, size=sd_e, horizon=irf_periods)
                arr_rows = irf_df.iloc[:irf_periods]
                for v in v_names:
                    if v in arr_rows.columns:
                        built_irfs[f"{v}_{shk}"] = arr_rows[v].to_numpy(dtype=float)
            if built_irfs:
                irfs = built_irfs

    oo_dict: dict[str, Any] = {"dr": dr_dict, "steady_state": np.asarray(dr.ys, dtype=float)}
    if moments is not None:
        if hasattr(moments, "moments") and "Mean" in moments.moments.columns:
            oo_dict["mean"] = moments.moments.loc[v_names, "Mean"].to_numpy(dtype=float)
        elif isinstance(moments, Mapping) and "mean" in moments:
            oo_dict["mean"] = np.asarray(moments["mean"], dtype=float)
        if hasattr(moments, "covariance"):
            oo_dict["var"] = moments.covariance.loc[v_names, v_names].to_numpy(dtype=float)
        elif isinstance(moments, Mapping) and "var" in moments:
            oo_dict["var"] = np.asarray(moments["var"], dtype=float)
        if hasattr(moments, "autocorr"):
            oo_dict["autocorr"] = moments.autocorr.loc[v_names].to_numpy(dtype=float)
        elif isinstance(moments, Mapping) and "autocorr" in moments:
            oo_dict["autocorr"] = np.asarray(moments["autocorr"], dtype=float)

    if irfs is not None:
        oo_dict["irfs"] = {str(k): np.asarray(v, dtype=float) for k, v in irfs.items()}

    M_dict: dict[str, Any] = {
        "endo_names": np.array(v_names),
        "exo_names": np.array(e_names),
        "state_var": state_var,
    }
    cov = shock_cov
    if cov is None:
        cov = getattr(dr_or_solution, "shock_cov", None)
    if cov is not None:
        M_dict["Sigma_e"] = np.asarray(cov, dtype=float)

    payload: dict[str, Any] = {
        "oo_": oo_dict,
        "M_": M_dict,
        "__meta__": {
            "format": "puremacro.dynare.parity.v1",
            "dynare_version": dynare_version,
            "variable_names": v_names,
            "state_names": s_names,
            "shock_names": e_names,
        },
    }

    if path is not None:
        out_p = Path(path).expanduser()
        suf = out_p.suffix.lower()
        if suf == ".json":
            json_doc: dict[str, Any] = {
                "format": "puremacro.dynare.parity.v1",
                "dynare_version": dynare_version,
                "variable_names": v_names,
                "state_names": s_names,
                "shock_names": e_names,
                "dr": {k: v.tolist() for k, v in dr_dict.items()},
                "steady_state": dr_dict["ys"].tolist(),
            }
            for k in ("mean", "var", "autocorr"):
                if k in oo_dict:
                    json_doc[k] = np.asarray(oo_dict[k], dtype=float).tolist()
            if "irfs" in oo_dict:
                json_doc["irfs"] = {k: np.asarray(v, dtype=float).tolist() for k, v in oo_dict["irfs"].items()}
            if "Sigma_e" in M_dict:
                json_doc["shock_cov"] = np.asarray(M_dict["Sigma_e"], dtype=float).tolist()
            out_p.write_text(json.dumps(json_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        elif suf == ".npz":
            npz_arrays: dict[str, Any] = {
                "__meta__": np.array(json.dumps(payload["__meta__"])),
                "endo_names": np.array(v_names, dtype="U"),
                "exo_names": np.array(e_names, dtype="U"),
            }
            for k, v in dr_dict.items():
                npz_arrays[f"dr.{k}"] = np.asarray(v)
            for k in ("steady_state", "mean", "var", "autocorr"):
                if k in oo_dict:
                    npz_arrays[k] = np.asarray(oo_dict[k], dtype=float)
            if "irfs" in oo_dict:
                for ik, iv in oo_dict["irfs"].items():
                    npz_arrays[f"irfs.{ik}"] = np.asarray(iv, dtype=float)
            if "Sigma_e" in M_dict:
                npz_arrays["M_.Sigma_e"] = np.asarray(M_dict["Sigma_e"], dtype=float)
            np.savez_compressed(out_p, **npz_arrays)
        elif suf == ".mat":
            from scipy.io import savemat

            mat_dr = dict(dr_dict)
            mat_dr["order_var"] = order_var[:, None]
            mat_dr["state_var"] = state_var[:, None]
            if "ghs2" in mat_dr and mat_dr["ghs2"].ndim == 1:
                mat_dr["ghs2"] = mat_dr["ghs2"][:, None]
            mat_oo = {k: v for k, v in oo_dict.items() if k != "dr"}
            mat_oo["dr"] = mat_dr
            savemat(str(out_p), {"oo_": mat_oo, "M_": M_dict})
        else:
            raise ValueError(f"Unsupported export extension {suf!r}; expected .json, .npz, or .mat")

    return payload


def _oo_as_dict(results: dict) -> dict:
    """Return ``oo_`` as a plain dict (handles scipy's mat_struct wrappers)."""
    if isinstance(results, (str, Path)):
        if str(results).lower().endswith(".mat"):
            raise TypeError(_PATH_INPUT_REMOVED)
        results = load_reference_payload(results)
    elif not isinstance(results, Mapping):
        raise TypeError(f"Expected a Dynare results dict, got {type(results).__name__}")
    raw = _normalize_loaded_mapping(results) if "oo_" not in results else dict(results)
    if "oo_" not in raw:
        raise KeyError("results mapping does not contain oo_ — is this a Dynare results structure?")
    oo = raw["oo_"]
    if hasattr(oo, "_fieldnames"):
        return {name: getattr(oo, name) for name in oo._fieldnames}
    if isinstance(oo, Mapping):
        return dict(oo)
    raise TypeError(f"Unrecognized oo_ type: {type(oo)}")


def _irfs_as_dict(irfs_obj: Any) -> dict:
    """Dynare's oo_.irfs may be a mat_struct or a dict depending on scipy version."""
    if hasattr(irfs_obj, "_fieldnames"):
        return {name: getattr(irfs_obj, name) for name in irfs_obj._fieldnames}
    if isinstance(irfs_obj, Mapping):
        return dict(irfs_obj)
    raise TypeError(f"Unrecognized oo_.irfs type: {type(irfs_obj)}")


def _get_irf_series(irfs_dict: dict, var: str, shock: str) -> np.ndarray:
    key = f"{var}_{shock}"
    if key not in irfs_dict:
        raise KeyError(f"oo_.irfs has no {key} — available keys: {list(irfs_dict.keys())}")
    return np.atleast_1d(np.asarray(irfs_dict[key]).squeeze()).astype(float)


def load_irfs(
    results: dict,
    *,
    var_names: list[str],
    shock_names: list[str],
    horizon: int,
) -> DynareIRF:
    oo = _oo_as_dict(results)
    if "irfs" not in oo:
        raise KeyError("oo_ has no 'irfs' field")
    irfs = _irfs_as_dict(oo["irfs"])

    n_vars = len(var_names)
    n_shocks = len(shock_names)
    ir = np.zeros((n_vars, n_shocks, horizon + 1))
    for i, v in enumerate(var_names):
        for j, s in enumerate(shock_names):
            series = _get_irf_series(irfs, v, s)
            if len(series) < horizon:
                raise ValueError(f"IRF {v}_{s} has length {len(series)}, need at least {horizon}")
            ir[i, j, 1 : horizon + 1] = series[:horizon]
    return DynareIRF(ir=ir, var_names=list(var_names), shock_names=list(shock_names), horizon=horizon)


def load_fevd(
    results: dict,
    *,
    var_names: list[str],
    shock_names: list[str],
    horizons: list[int],
) -> DynareFEVD:
    oo = _oo_as_dict(results)
    n_vars = len(var_names)
    n_shocks = len(shock_names)
    H = len(horizons)

    if "variance_decomposition_ME" in oo:
        shares = np.asarray(oo["variance_decomposition_ME"], dtype=float)
        if shares.ndim == 2:
            shares = shares[:, :, None]
        if shares.shape[:2] != (n_vars, n_shocks):
            shares = shares.reshape(n_vars, n_shocks, -1)
        if shares.shape[-1] == 1 and H > 1:
            shares = np.broadcast_to(shares, (n_vars, n_shocks, H)).copy()
        elif shares.shape[-1] != H:
            shares = shares[..., :H]
    elif "gamma_y" in oo:
        shares = np.ones((n_vars, n_shocks, H))
    else:
        raise KeyError("Neither variance_decomposition_ME nor gamma_y is in oo_")

    return DynareFEVD(
        shares=shares,
        var_names=list(var_names),
        shock_names=list(shock_names),
        horizons=list(horizons),
    )


def _extract_name_list(raw_names: Any) -> list[str]:
    """Extract list of clean strings from MATLAB 2D char matrix, object array, or list."""
    if raw_names is None:
        return []
    if isinstance(raw_names, (list, tuple)):
        return [str(x).strip() for x in raw_names]
    arr = np.asarray(raw_names)
    if arr.ndim == 2 and arr.dtype.kind in ("U", "S", "a"):
        return ["".join(row).strip() for row in arr]
    if arr.ndim == 2 and (arr.shape[0] == 1 or arr.shape[1] == 1):
        out = []
        for item in arr.ravel():
            if isinstance(item, np.ndarray):
                sub = item.ravel()
                out.append("".join(str(c) for c in sub).strip() if len(sub) > 1 else str(sub[0]).strip())
            else:
                out.append(str(item).strip())
        return out
    if arr.ndim == 1:
        out = []
        for item in arr:
            if isinstance(item, (np.ndarray, list)):
                out.append("".join(str(c) for c in item).strip())
            else:
                out.append(str(item).strip())
        return out
    return [str(arr).strip()]


def _unfold_ghxx(ghxx_raw: np.ndarray, n_v: int, n_x: int) -> np.ndarray:
    """Unfold second-order tensor from folded symmetric format into ``(n_v, n_x^2)``."""
    ghxx_raw = np.atleast_2d(ghxx_raw)
    if ghxx_raw.shape[1] == n_x * n_x:
        return ghxx_raw
    n_folded = n_x * (n_x + 1) // 2
    if ghxx_raw.shape[1] != n_folded:
        raise ValueError(
            f"ghxx has {ghxx_raw.shape[1]} columns, expected {n_x**2} (unfolded) "
            f"or {n_folded} (folded) for {n_x} states"
        )
    unfolded = np.zeros((n_v, n_x * n_x), dtype=float)
    col = 0
    for i in range(n_x):
        for j in range(i, n_x):
            val = ghxx_raw[:, col]
            unfolded[:, i * n_x + j] = val
            unfolded[:, j * n_x + i] = val
            col += 1
    return unfolded


def _unfold_symmetric_3d(raw_3: np.ndarray, n_v: int, m: int, label: str) -> np.ndarray:
    """Unfold third-order symmetric tensor from folded ``m(m+1)(m+2)/6`` or 4D into ``(n_v, m^3)``."""
    arr = np.asarray(raw_3, dtype=float)
    if arr.ndim == 4 and arr.shape == (n_v, m, m, m):
        return arr.reshape(n_v, m**3)
    if arr.ndim == 0:
        arr = arr.reshape(1, 1)
    elif arr.ndim == 1:
        arr = arr[:, None] if arr.shape[0] == n_v else arr[None, :]
    if arr.shape[1] == m**3:
        return arr
    n_folded = m * (m + 1) * (m + 2) // 6
    if arr.shape[1] != n_folded:
        raise ValueError(
            f"{label} has {arr.shape[1]} columns, expected {m**3} (unfolded) "
            f"or {n_folded} (folded) for dimension {m}"
        )
    unfolded = np.zeros((n_v, m, m, m), dtype=float)
    col = 0
    for i in range(m):
        for j in range(i, m):
            for k in range(j, m):
                val = arr[:, col]
                for a, b, c in {
                    (i, j, k), (i, k, j), (j, i, k),
                    (j, k, i), (k, i, j), (k, j, i),
                }:
                    unfolded[:, a, b, c] = val
                col += 1
    return unfolded.reshape(n_v, m**3)


def _unfold_xxu(raw_xxu: np.ndarray, n_v: int, n_x: int, n_u: int) -> np.ndarray:
    """Unfold ``ghxxu`` from ``(n_v, (n_x(n_x+1)/2)*n_u)`` or 4D into ``(n_v, n_x^2 * n_u)``."""
    arr = np.asarray(raw_xxu, dtype=float)
    if arr.ndim == 4 and arr.shape == (n_v, n_x, n_x, n_u):
        return arr.reshape(n_v, n_x * n_x * n_u)
    if arr.ndim == 0:
        arr = arr.reshape(1, 1)
    elif arr.ndim == 1:
        arr = arr[:, None] if arr.shape[0] == n_v else arr[None, :]
    full_cols = n_x * n_x * n_u
    if arr.shape[1] == full_cols:
        return arr
    n_folded = (n_x * (n_x + 1) // 2) * n_u
    if arr.shape[1] != n_folded:
        raise ValueError(
            f"ghxxu has {arr.shape[1]} columns, expected {full_cols} (unfolded) or {n_folded} (folded)"
        )
    unfolded = np.zeros((n_v, n_x, n_x, n_u), dtype=float)
    col = 0
    for i in range(n_x):
        for j in range(i, n_x):
            for u in range(n_u):
                val = arr[:, col]
                unfolded[:, i, j, u] = val
                unfolded[:, j, i, u] = val
                col += 1
    return unfolded.reshape(n_v, full_cols)


def _unfold_xuu(raw_xuu: np.ndarray, n_v: int, n_x: int, n_u: int) -> np.ndarray:
    """Unfold ``ghxuu`` from ``(n_v, n_x*(n_u(n_u+1)/2))`` or 4D into ``(n_v, n_x * n_u^2)``."""
    arr = np.asarray(raw_xuu, dtype=float)
    if arr.ndim == 4 and arr.shape == (n_v, n_x, n_u, n_u):
        return arr.reshape(n_v, n_x * n_u * n_u)
    if arr.ndim == 0:
        arr = arr.reshape(1, 1)
    elif arr.ndim == 1:
        arr = arr[:, None] if arr.shape[0] == n_v else arr[None, :]
    full_cols = n_x * n_u * n_u
    if arr.shape[1] == full_cols:
        return arr
    n_folded = n_x * (n_u * (n_u + 1) // 2)
    if arr.shape[1] != n_folded:
        raise ValueError(
            f"ghxuu has {arr.shape[1]} columns, expected {full_cols} (unfolded) or {n_folded} (folded)"
        )
    unfolded = np.zeros((n_v, n_x, n_u, n_u), dtype=float)
    col = 0
    for i in range(n_x):
        for u1 in range(n_u):
            for u2 in range(u1, n_u):
                val = arr[:, col]
                unfolded[:, i, u1, u2] = val
                unfolded[:, i, u2, u1] = val
                col += 1
    return unfolded.reshape(n_v, full_cols)


def _coerce_2d_dr(arr_in: Any, n_v: int, expected_cols: int, label: str) -> np.ndarray:
    arr = np.asarray(arr_in, dtype=float)
    if arr.ndim == 0:
        arr = arr.reshape(1, 1)
    elif arr.ndim == 1:
        if n_v == 1 and arr.shape[0] == expected_cols:
            arr = arr[None, :]
        elif expected_cols == 1 and arr.shape[0] == n_v:
            arr = arr[:, None]
        elif arr.size == n_v * expected_cols:
            arr = arr.reshape(n_v, expected_cols)
        else:
            arr = arr[:, None]
    elif arr.ndim > 2 and arr.shape[0] == n_v and int(np.prod(arr.shape[1:])) == expected_cols:
        arr = arr.reshape(n_v, expected_cols)
    if arr.shape != (n_v, expected_cols):
        raise ValueError(f"{label} has shape {arr.shape}, expected {(n_v, expected_cols)}")
    return arr


def load_dynare_dr(
    results: dict | Mapping[str, Any] | str | Path,
    *,
    order: int = 1,
    var_names: Sequence[str] | None = None,
    state_names: Sequence[str] | None = None,
    shock_names: Sequence[str] | None = None,
) -> DynareDR | Dynare2ndDR | Dynare3rdDR:
    """Load decision rules from a Dynare ``oo_.dr`` structure or ``.json``/``.npz`` reference bundle.

    Parameters
    ----------
    results : Mapping | str | Path
        Dynare results mapping holding ``oo_`` (or a ``.json`` / ``.npz`` bundle path).
        Direct ``.mat`` paths raise ``TypeError`` per the 4.0.0 contract; use
        :func:`load_reference_bundle` or ``scipy.io.loadmat`` for ``.mat`` files.
    order : {1, 2, 3}, default 1
        Perturbation order: 1 (:class:`DynareDR`), 2 (:class:`Dynare2ndDR`),
        or 3 (:class:`Dynare3rdDR`).
    """
    if order not in (1, 2, 3):
        raise ValueError(f"load_dynare_dr supports order in (1, 2, 3), got {order!r}")
    if isinstance(results, (str, Path)):
        if str(results).lower().endswith(".mat"):
            raise TypeError(_PATH_INPUT_REMOVED)
        raw = load_reference_payload(results)
    elif isinstance(results, Mapping):
        raw = _normalize_loaded_mapping(results) if "oo_" not in results else dict(results)
    else:
        raise TypeError(f"Expected a Dynare results dict, got {type(results).__name__}")

    if "oo_" not in raw:
        raise KeyError(
            "results mapping does not contain an 'oo_' structure "
            f"(top-level keys: {sorted(k for k in raw if not str(k).startswith('__'))[:10]})"
        )

    oo = _to_plain_dict(raw["oo_"])
    if "dr" not in oo or oo["dr"] is None:
        raise KeyError("results mapping does not contain an 'oo_.dr' structure")
    dr = _to_plain_dict(oo["dr"])

    M = _to_plain_dict(raw.get("M_", {})) if isinstance(raw, Mapping) and "M_" in raw else {}

    if "ghx" not in dr or "ghu" not in dr:
        raise KeyError("oo_.dr missing required decision rule fields 'ghx' or 'ghu'")
    ghx = np.asarray(dr["ghx"], dtype=float)
    if ghx.ndim == 0:
        ghx = ghx.reshape(1, 1)
    elif ghx.ndim == 1:
        n_endo_hint = len(var_names) if var_names is not None else len(_extract_name_list(M.get("endo_names")))
        if n_endo_hint == 1 and ghx.shape[0] > 1:
            ghx = ghx[None, :]
        else:
            ghx = ghx[:, None]
    n_v, n_x = ghx.shape

    ghu = np.asarray(dr["ghu"], dtype=float)
    if ghu.ndim == 0:
        ghu = ghu.reshape(1, 1)
    elif ghu.ndim == 1:
        n_exo_hint = len(shock_names) if shock_names is not None else len(_extract_name_list(M.get("exo_names")))
        if n_v == 1 and n_exo_hint > 1 and ghu.shape[0] == n_exo_hint:
            ghu = ghu[None, :]
        elif ghu.shape[0] == n_v:
            ghu = ghu[:, None]
        else:
            ghu = ghu[None, :]
    _, n_u = ghu.shape

    order_var = dr.get("order_var", None)
    inv_p: np.ndarray | None = None
    if order_var is not None:
        ov = np.asarray(order_var, dtype=int).ravel()
        if len(ov) != n_v:
            raise ValueError("order_var must contain one index per endogenous variable")
        p_idx = ov - 1 if np.min(ov) >= 1 else ov
        if sorted(p_idx.tolist()) != list(range(n_v)):
            raise ValueError("order_var must be a permutation of the endogenous variables")
        inv_p = np.argsort(p_idx)
        ghx = ghx[inv_p, :]
        ghu = ghu[inv_p, :]

    ys_raw = dr.get("ys", None)
    if ys_raw is None:
        ys_raw = oo.get("steady_state", np.zeros(n_v))
    ys = np.asarray(ys_raw, dtype=float).ravel()
    if len(ys) != n_v:
        raise ValueError(f"ys has {len(ys)} entries; expected {n_v}")

    if var_names is not None:
        v_names = tuple(var_names)
    elif "endo_names" in M and M["endo_names"] is not None and np.size(M["endo_names"]) > 0:
        v_names = tuple(_extract_name_list(M["endo_names"]))
    else:
        v_names = tuple(f"y{i+1}" for i in range(n_v))

    if state_names is not None:
        s_names = tuple(state_names)
    elif dr.get("state_var") is not None:
        s_idx = np.asarray(dr["state_var"]).ravel().astype(int) - 1
        if len(s_idx) != n_x or np.any((s_idx < 0) | (s_idx >= n_v)) or len(set(s_idx)) != n_x:
            raise ValueError("oo_.dr.state_var does not identify the ghx columns")
        s_names = tuple(v_names[i] for i in s_idx)
    elif "state_var" in M and M["state_var"] is not None and np.size(M["state_var"]) > 0:
        sv_obj = M["state_var"]
        if isinstance(sv_obj, dict) and "declaration_order" in sv_obj:
            s_idx = np.asarray(sv_obj["declaration_order"]).ravel().astype(int) - 1
        elif hasattr(sv_obj, "dtype") and sv_obj.dtype.names and "declaration_order" in sv_obj.dtype.names:
            s_idx = np.asarray(sv_obj["declaration_order"]).ravel().astype(int) - 1
        else:
            s_idx = np.asarray(sv_obj).ravel().astype(int) - 1
        s_names = tuple(v_names[i] for i in s_idx if 0 <= i < len(v_names))
    else:
        s_names = tuple(f"y{i+1}" for i in range(n_x))

    if shock_names is not None:
        e_names = tuple(shock_names)
    elif "exo_names" in M and M["exo_names"] is not None and np.size(M["exo_names"]) > 0:
        e_names = tuple(_extract_name_list(M["exo_names"]))
    else:
        e_names = ("e",) if n_u == 1 else tuple(f"e{i+1}" for i in range(n_u))

    df_ghx = pd.DataFrame(ghx, index=list(v_names), columns=list(s_names))
    df_ghu = pd.DataFrame(ghu, index=list(v_names), columns=list(e_names))
    s_ys = pd.Series(ys, index=list(v_names))

    if order == 1:
        return DynareDR(
            ghx=df_ghx,
            ghu=df_ghu,
            ys=s_ys,
            state_variables=s_names,
            variable_names=v_names,
            shock_names=e_names,
        )

    # Order >= 2 extraction
    if "ghxx" not in dr or dr["ghxx"] is None:
        raise KeyError(f"oo_.dr has no 'ghxx' field required for order={order}")

    ghxx_raw = np.asarray(dr["ghxx"], dtype=float)
    if ghxx_raw.ndim == 0:
        ghxx_raw = ghxx_raw.reshape(1, 1)
    elif ghxx_raw.ndim == 1:
        ghxx_raw = ghxx_raw[:, None] if ghxx_raw.shape[0] == n_v else ghxx_raw[None, :]
    elif ghxx_raw.ndim == 3 and ghxx_raw.shape == (n_v, n_x, n_x):
        ghxx_raw = ghxx_raw.reshape(n_v, n_x * n_x)
    if ghxx_raw.shape[1] == n_x * (n_x + 1) // 2 and ghxx_raw.shape[1] != n_x**2:
        ghxx_raw = _unfold_ghxx(ghxx_raw, n_v, n_x)
    if inv_p is not None:
        ghxx_raw = ghxx_raw[inv_p, :]

    if "ghs2" in dr and dr["ghs2"] is not None:
        ghs2_raw = np.asarray(dr["ghs2"], dtype=float).ravel()
        if len(ghs2_raw) != n_v:
            raise ValueError(f"ghs2 has {len(ghs2_raw)} entries; expected {n_v}")
        if inv_p is not None:
            ghs2_raw = ghs2_raw[inv_p]
    else:
        ghs2_raw = np.zeros(n_v)
    s_ghs2 = pd.Series(ghs2_raw, index=list(v_names))

    if "ghxu" in dr and dr["ghxu"] is not None:
        ghxu_raw = _coerce_2d_dr(dr["ghxu"], n_v, n_x * n_u, "ghxu")
        if inv_p is not None:
            ghxu_raw = ghxu_raw[inv_p, :]
    else:
        ghxu_raw = np.zeros((n_v, n_x * n_u))

    if "ghuu" in dr and dr["ghuu"] is not None:
        ghuu_raw = np.asarray(dr["ghuu"], dtype=float)
        if ghuu_raw.ndim == 0:
            ghuu_raw = ghuu_raw.reshape(1, 1)
        elif ghuu_raw.ndim == 1:
            ghuu_raw = ghuu_raw[:, None] if ghuu_raw.shape[0] == n_v else ghuu_raw[None, :]
        elif ghuu_raw.ndim == 3 and ghuu_raw.shape == (n_v, n_u, n_u):
            ghuu_raw = ghuu_raw.reshape(n_v, n_u * n_u)
        if ghuu_raw.shape[1] == n_u * (n_u + 1) // 2 and ghuu_raw.shape[1] != n_u**2:
            ghuu_raw = _unfold_ghxx(ghuu_raw, n_v, n_u)
        if inv_p is not None:
            ghuu_raw = ghuu_raw[inv_p, :]
    else:
        ghuu_raw = np.zeros((n_v, n_u * n_u))

    cols_xx = [f"{s1}_{s2}" for s1 in s_names for s2 in s_names]
    cols_xu = [f"{s}_{e}" for s in s_names for e in e_names]
    cols_uu = [f"{e1}_{e2}" for e1 in e_names for e2 in e_names]

    df_ghxx = pd.DataFrame(ghxx_raw, index=list(v_names), columns=cols_xx)
    df_ghxu = pd.DataFrame(ghxu_raw, index=list(v_names), columns=cols_xu)
    df_ghuu = pd.DataFrame(ghuu_raw, index=list(v_names), columns=cols_uu)

    if order == 2:
        return Dynare2ndDR(
            ghx=df_ghx,
            ghu=df_ghu,
            ghxx=df_ghxx,
            ghxu=df_ghxu,
            ghuu=df_ghuu,
            ghs2=s_ghs2,
            ys=s_ys,
            state_variables=s_names,
            variable_names=v_names,
            shock_names=e_names,
        )

    # Order 3 extraction
    from .pruning import Dynare3rdDR

    if "ghxxx" not in dr or dr["ghxxx"] is None:
        raise KeyError("oo_.dr has no 'ghxxx' field required for order=3")

    ghxxx_raw = _unfold_symmetric_3d(dr["ghxxx"], n_v, n_x, "ghxxx")
    ghxxu_raw = (
        _unfold_xxu(dr["ghxxu"], n_v, n_x, n_u)
        if dr.get("ghxxu") is not None
        else np.zeros((n_v, n_x * n_x * n_u))
    )
    ghxuu_raw = (
        _unfold_xuu(dr["ghxuu"], n_v, n_x, n_u)
        if dr.get("ghxuu") is not None
        else np.zeros((n_v, n_x * n_u * n_u))
    )
    ghuuu_raw = (
        _unfold_symmetric_3d(dr["ghuuu"], n_v, n_u, "ghuuu")
        if dr.get("ghuuu") is not None
        else np.zeros((n_v, n_u**3))
    )
    ghxss_raw = (
        _coerce_2d_dr(dr["ghxss"], n_v, n_x, "ghxss")
        if dr.get("ghxss") is not None
        else np.zeros((n_v, n_x))
    )
    ghuss_raw = (
        _coerce_2d_dr(dr["ghuss"], n_v, n_u, "ghuss")
        if dr.get("ghuss") is not None
        else np.zeros((n_v, n_u))
    )

    if inv_p is not None:
        ghxxx_raw = ghxxx_raw[inv_p, :]
        ghxxu_raw = ghxxu_raw[inv_p, :]
        ghxuu_raw = ghxuu_raw[inv_p, :]
        ghuuu_raw = ghuuu_raw[inv_p, :]
        ghxss_raw = ghxss_raw[inv_p, :]
        ghuss_raw = ghuss_raw[inv_p, :]

    cols_xxx = [f"{s1}_{s2}_{s3}" for s1 in s_names for s2 in s_names for s3 in s_names]
    cols_xxu = [f"{s1}_{s2}_{e}" for s1 in s_names for s2 in s_names for e in e_names]
    cols_xuu = [f"{s}_{e1}_{e2}" for s in s_names for e1 in e_names for e2 in e_names]
    cols_uuu = [f"{e1}_{e2}_{e3}" for e1 in e_names for e2 in e_names for e3 in e_names]

    return Dynare3rdDR(
        ghx=df_ghx,
        ghu=df_ghu,
        ghxx=df_ghxx,
        ghxu=df_ghxu,
        ghuu=df_ghuu,
        ghs2=s_ghs2,
        ghxxx=pd.DataFrame(ghxxx_raw, index=list(v_names), columns=cols_xxx),
        ghxxu=pd.DataFrame(ghxxu_raw, index=list(v_names), columns=cols_xxu),
        ghxuu=pd.DataFrame(ghxuu_raw, index=list(v_names), columns=cols_xuu),
        ghuuu=pd.DataFrame(ghuuu_raw, index=list(v_names), columns=cols_uuu),
        ghxss=pd.DataFrame(ghxss_raw, index=list(v_names), columns=list(s_names)),
        ghuss=pd.DataFrame(ghuss_raw, index=list(v_names), columns=list(e_names)),
        ys=s_ys,
        state_variables=s_names,
        variable_names=v_names,
        shock_names=e_names,
    )


def load_dynare_moments(results: dict | Mapping[str, Any] | str | Path) -> dict[str, np.ndarray]:
    """Parse theoretical moments and autocorrelations from Dynare results."""
    if isinstance(results, (str, Path)):
        if str(results).lower().endswith(".mat"):
            raise TypeError(_PATH_INPUT_REMOVED)
        raw = load_reference_payload(results)
    elif isinstance(results, Mapping):
        raw = _normalize_loaded_mapping(results) if "oo_" not in results else dict(results)
    else:
        raise TypeError(f"Expected a Dynare results dict, got {type(results).__name__}")

    if "oo_" not in raw:
        raise KeyError("results mapping does not contain 'oo_' (is this a Dynare results structure?)")

    oo = _to_plain_dict(raw["oo_"])
    out: dict[str, np.ndarray] = {}

    if "mean" in oo and oo["mean"] is not None:
        out["mean"] = np.asarray(oo["mean"], dtype=float).squeeze()
    elif "steady_state" in oo and oo["steady_state"] is not None:
        out["mean"] = np.asarray(oo["steady_state"], dtype=float).squeeze()
    else:
        out["mean"] = np.array([], dtype=float)

    if "var" in oo and oo["var"] is not None:
        out["var"] = np.asarray(oo["var"], dtype=float)
    elif "gamma_y" in oo and oo["gamma_y"] is not None:
        out["var"] = np.asarray(oo["gamma_y"], dtype=float)
    else:
        out["var"] = np.array([], dtype=float)

    if "autocorr" in oo and oo["autocorr"] is not None:
        autocorr = oo["autocorr"]
        if (
            isinstance(autocorr, (list, tuple))
            and len(autocorr) > 0
            and np.asarray(autocorr[0]).ndim >= 2
        ):
            out["autocorr"] = np.stack([np.asarray(m, dtype=float) for m in autocorr], axis=-1)
        else:
            out["autocorr"] = np.asarray(autocorr, dtype=float)
    else:
        out["autocorr"] = np.array([], dtype=float)

    return out


__all__ = [
    "DynareFEVD",
    "DynareIRF",
    "export_reference_bundle",
    "load_dynare_dr",
    "load_dynare_moments",
    "load_fevd",
    "load_irfs",
    "load_reference_bundle",
    "load_reference_payload",
]
