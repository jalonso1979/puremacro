"""Automated Dynare Parity Verification Harness for puremacro.

Provides rigorous automated validation comparing puremacro DSGE solutions at
perturbation orders 1, 2, and 3 against Dynare ``oo_`` structures or offline
reference bundles (``.json``, ``.npz`` with ``allow_pickle=False``, or numeric
SciPy ``loadmat`` ``.mat`` files).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

from ._results import (
    Dynare2ndDR,
    DynareDR,
    ModelParityResult,
    ParityDashboardResult,
)
from .dynare_results import (
    _irfs_as_dict,
    _to_plain_dict,
    load_dynare_dr,
    load_dynare_moments,
    load_reference_payload,
)
from .pruning import Dynare3rdDR

_MAT_INPUT_REMOVED = (
    "puremacro 4.0.0 no longer reads MATLAB .mat files as model specifications. "
    "Pass a .mod file or solved PureMacro model as the first argument, and supply "
    "the Dynare reference bundle (.json, .npz, .mat, or oo_ dict) as the second."
)


DEFAULT_TOLERANCES: dict[str, float] = {
    "ys": 1e-6,
    "shock_cov": 1e-10,
    "ghx": 1e-6,
    "ghu": 1e-6,
    "ghxx": 1e-4,
    "ghxu": 1e-4,
    "ghuu": 1e-4,
    "ghs2": 1e-4,
    "ghxxx": 1e-6,
    "ghxxu": 1e-6,
    "ghxuu": 1e-6,
    "ghuuu": 1e-6,
    "ghxss": 1e-6,
    "ghuss": 1e-6,
    "mean": 1e-5,
    "var": 1e-5,
    "autocorr": 1e-5,
    "irfs": 1e-6,
}

_FIELD_AXES: dict[str, str] = {
    "ys": "",
    "ghx": "x",
    "ghu": "u",
    "ghxx": "xx",
    "ghxu": "xu",
    "ghuu": "uu",
    "ghs2": "",
    "ghxxx": "xxx",
    "ghxxu": "xxu",
    "ghxuu": "xuu",
    "ghuuu": "uuu",
    "ghxss": "x",
    "ghuss": "u",
}


def _resolve_tolerances(tol: float | Mapping[str, float] | None) -> dict[str, float]:
    """Resolve tolerance dictionary against defaults."""
    tols = dict(DEFAULT_TOLERANCES)
    if tol is None:
        return tols
    if isinstance(tol, (int, float)):
        val = float(tol)
        return {k: val for k in tols}
    if isinstance(tol, Mapping):
        tols.update({k: float(v) for k, v in tol.items()})
    return tols


def _call_theoretical_moments(model: Any, lags: int, pruning: bool = False, order: int = 1) -> Any:
    """Call ``model.theoretical_moments`` requesting ``lags`` autocorrelation lags."""
    import inspect

    params: Mapping[str, inspect.Parameter]
    try:
        params = inspect.signature(model.theoretical_moments).parameters
    except (TypeError, ValueError):
        params = {}
    accepts_any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    if pruning and order == 2:
        if "pruning" not in params:
            raise TypeError(f"{type(model).__name__}.theoretical_moments has no pruned-moment option")
        return model.theoretical_moments(lags=lags, pruning=True)
    if "lags" in params and "ar" not in params:
        return model.theoretical_moments(lags=lags)
    if "ar" in params or accepts_any:
        return model.theoretical_moments(ar=lags)
    return model.theoretical_moments()


def _resolve_shock_covariance(model: Any) -> np.ndarray | None:
    """Innovation covariance a puremacro object declares, or ``None``."""
    if hasattr(model, "_shock_cov") and not hasattr(model, "shock_cov"):
        if getattr(model, "_shock_cov", None) is None:
            return None
        resolver = getattr(model, "_shock_covariance", None)
        cov = resolver(None) if callable(resolver) else model._shock_cov
    else:
        cov = getattr(model, "shock_cov", None)
        if cov is None:
            cov = getattr(model, "Sigma", None)
    if cov is None:
        return None
    try:
        return np.asarray(cov, dtype=float)
    except (TypeError, ValueError):
        return None


def _zero_variance_rows(th: Any, pm_vars: Sequence[str]) -> np.ndarray | None:
    """Boolean mask of variables whose puremacro theoretical variance is exactly zero."""
    try:
        if hasattr(th, "covariance"):
            var = np.diag(th.covariance.loc[list(pm_vars), list(pm_vars)].to_numpy(dtype=float))
        else:
            var = np.asarray(th.variance, dtype=float).reshape(len(pm_vars))
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    return ~(var > 0.0)


def verify_dynare_parity(
    puremacro_model: Any,
    dynare_output: Any,
    order: int = 1,
    tol: float | Mapping[str, float] | None = None,
    pruning: bool = False,
    *,
    defines: Mapping[str, int | float | bool] | None = None,
) -> ParityDashboardResult:
    """Verify puremacro DSGE model solution against Dynare output at order 1, 2, or 3.

    Parameters
    ----------
    puremacro_model : LinearModel | PrunedDSGESolution | Order3PrunedSolution | DynareDR | str | Path
        Solved puremacro model instance or path to a ``.mod`` file.
    dynare_output : DynareDR | Dynare2ndDR | Dynare3rdDR | Mapping | str | Path
        Dynare decision rules, ``oo_`` mapping, or path to an offline reference bundle
        (``.json``, ``.npz`` loaded with ``allow_pickle=False``, or ``.mat`` loaded via
        ``scipy.io.loadmat``).
    order : {1, 2, 3}, default 1
        Perturbation order to compare.
    tol : float | Mapping[str, float], optional
        Per-tensor tolerance thresholds.
    pruning : bool, default False
        At order 2, compare supplied moments with exact pruned moments. At order 3,
        pruned Andreasen et al. (2018) moments are always used.
    defines : Mapping[str, int | float | bool], optional
        Macro definitions when ``puremacro_model`` is a ``.mod`` file path.

    Notes
    -----
    At ``order=2``, Dynare's ``stoch_simul(order=2)`` *without* the ``pruning`` option
    reports second-order risk-adjusted theoretical means together with first-order
    variances and autocorrelations, whereas ``stoch_simul(order=2, pruning)`` invokes
    ``disp_th_moments_pruned_state_space`` and reports exact pruned second moments.
    Set ``pruning=True`` to compare against pruned second-order moments; at ``order=3``,
    pruned Andreasen et al. (2018) moments are always used.
    """
    if order not in (1, 2, 3):
        raise ValueError("Parity supports orders 1, 2, and 3 only")
    t0 = time.perf_counter()
    tolerances = _resolve_tolerances(tol)
    model_name = "model"

    # 1. Resolve puremacro model
    pm_model: Any
    if isinstance(puremacro_model, (str, Path)):
        p_mod = Path(puremacro_model)
        model_name = p_mod.stem
        if p_mod.suffix.lower() == ".mat":
            raise TypeError(_MAT_INPUT_REMOVED)
        from .model import read_mod

        try:
            pm_model = read_mod(p_mod, defines=defines)
        except Exception:
            from .dynare import load_mod

            if defines:
                from ._mod_text import _preprocess_with_provenance
                from .inspection import _read_source

                raw_txt, src_lbl, base_dir = _read_source(p_mod)
                expanded_txt, _ = _preprocess_with_provenance(
                    raw_txt, source=src_lbl, base_dir=base_dir, defines=defines
                )
                pm_model = load_mod(expanded_txt, order=1 if order == 3 else order)
            else:
                pm_model = load_mod(p_mod, order=1 if order == 3 else order)
    else:
        pm_model = puremacro_model
        if hasattr(pm_model, "name") and pm_model.name:
            model_name = str(pm_model.name)

    # Extract puremacro decision rules at requested order
    pm_sol: Any = None
    pm_dr: Any = None
    if order == 3:
        if isinstance(pm_model, Dynare3rdDR):
            pm_dr = pm_model
        elif hasattr(pm_model, "decision_rules") and isinstance(pm_model.decision_rules(), Dynare3rdDR):
            pm_sol = pm_model
            pm_dr = pm_model.decision_rules()
        elif hasattr(pm_model, "solve"):
            pm_sol = pm_model.solve(order=3)
            pm_dr = pm_sol.decision_rules()
        elif hasattr(pm_model, "solve_3rd_order"):
            pm_sol = pm_model.solve_3rd_order()
            pm_dr = pm_sol.decision_rules()
        elif hasattr(pm_model, "solve_third_order"):
            pm_sol = pm_model.solve_third_order()
            pm_dr = pm_sol.decision_rules()
        elif isinstance(pm_model, (DynareDR, Dynare2ndDR)):
            pm_dr = pm_model
        else:
            raise TypeError(f"Cannot extract order 3 decision rules from {type(pm_model)}")
    elif order == 2:
        if isinstance(pm_model, (Dynare2ndDR, Dynare3rdDR)):
            pm_dr = pm_model
        elif hasattr(pm_model, "decision_rules") and isinstance(
            pm_model.decision_rules(), (Dynare2ndDR, Dynare3rdDR)
        ):
            pm_sol = pm_model
            pm_dr = pm_model.decision_rules()
        elif hasattr(pm_model, "solve"):
            pm_sol = pm_model.solve(order=2)
            pm_dr = pm_sol.decision_rules()
        elif hasattr(pm_model, "solve_second_order"):
            pm_sol = pm_model.solve_second_order()
            pm_dr = pm_sol.decision_rules()
        elif hasattr(pm_model, "decision_rules"):
            pm_dr = pm_model.decision_rules()
        elif isinstance(pm_model, DynareDR):
            pm_dr = pm_model
        else:
            raise TypeError(f"Cannot extract order {order} decision rules from {type(pm_model)}")
    else:
        if hasattr(pm_model, "decision_rules"):
            pm_sol = pm_model
            pm_dr = pm_model.decision_rules()
        elif hasattr(pm_model, "solve"):
            pm_sol = pm_model.solve(order=1)
            pm_dr = pm_sol.decision_rules()
        elif isinstance(pm_model, (DynareDR, Dynare2ndDR, Dynare3rdDR)):
            pm_dr = pm_model
        else:
            raise TypeError(f"Cannot extract decision rules from {type(pm_model)}")

    moment_model = pm_sol if (pm_sol is not None and hasattr(pm_sol, "theoretical_moments")) else pm_model

    def unavailable(message: str, **details: Any) -> ParityDashboardResult:
        return ParityDashboardResult(
            passed=False,
            score=0.0,
            model_name=model_name,
            total_models=1,
            passed_models=0,
            failed_models=1,
            tolerances=tolerances,
            max_dev_ghx=np.nan,
            max_dev_ghu=np.nan,
            max_dev_ghxx=np.nan,
            max_dev_ghs2=np.nan,
            max_dev_moments=np.nan,
            max_dev_dr=np.nan,
            details={
                "status": "UNAVAILABLE",
                "error": message,
                "runtime_sec": time.perf_counter() - t0,
                **details,
            },
        )

    dyn_moments: dict[str, np.ndarray] = {}
    dyn_irfs: dict[str, np.ndarray] = {}
    raw: dict[str, Any] | None = None

    if isinstance(dynare_output, (DynareDR, Dynare2ndDR, Dynare3rdDR)):
        dyn_dr = dynare_output
    elif isinstance(dynare_output, (str, Path, Mapping)):
        try:
            if isinstance(dynare_output, Mapping) and "oo_" in dynare_output:
                raw = _to_plain_dict(dict(dynare_output))
            else:
                raw = load_reference_payload(dynare_output)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            return unavailable(str(exc), order2_missing=order == 2, order3_missing=order == 3)

        oo = raw.get("oo_")
        if oo is not None and not isinstance(oo, dict):
            if getattr(getattr(oo, "dtype", None), "names", None):
                return unavailable(
                    "oo_ is a numpy record array, not a struct/dict: load Dynare .mat files with "
                    "scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)",
                    order2_missing=order == 2,
                    order3_missing=order == 3,
                )
            return unavailable(
                f"oo_ is present but empty or not a results structure (got {type(oo).__name__})",
                order2_missing=order == 2,
                order3_missing=order == 3,
            )
        oo = oo if isinstance(oo, dict) else {}
        fields_obj = oo.get("dr")
        if fields_obj is not None and not isinstance(fields_obj, dict):
            return unavailable(
                "oo_.dr is present but empty or not a decision-rule structure "
                f"(got {type(fields_obj).__name__}); the Dynare run never populated it",
                order2_missing=order == 2,
                order3_missing=order == 3,
            )
        dr_fields = fields_obj if isinstance(fields_obj, dict) else {}
        required = ["ghx", "ghu"]
        if order >= 2:
            required += ["ghxx", "ghxu", "ghuu", "ghs2"]
        if order == 3:
            required += ["ghxxx", "ghxxu", "ghxuu", "ghuuu", "ghxss", "ghuss"]
        missing = [k for k in required if dr_fields.get(k) is None]
        if dr_fields.get("ys") is None and oo.get("steady_state") is None:
            missing.append("ys")
        if missing:
            return unavailable(
                f"Missing decision-rule fields: {missing}",
                order2_missing=order == 2,
                order3_missing=order == 3,
            )
        try:
            dyn_dr = load_dynare_dr(raw, order=order)
            parsed = load_dynare_moments(raw)
            dyn_moments = {
                k: parsed[k] for k in ("mean", "var", "autocorr") if oo.get(k) is not None
            }
            if isinstance(oo.get("irfs"), Mapping) or hasattr(oo.get("irfs"), "_fieldnames"):
                irf_map = _irfs_as_dict(oo["irfs"])
                dyn_irfs = {
                    str(k): np.atleast_1d(np.asarray(v, dtype=float)).ravel()
                    for k, v in irf_map.items()
                }
        except (KeyError, TypeError, ValueError) as exc:
            return unavailable(str(exc), order2_missing=order == 2, order3_missing=order == 3)
    else:
        raise TypeError(f"Unrecognized dynare_output type: {type(dynare_output)}")

    pm_vars = list(pm_dr.variable_names)
    dyn_vars = list(dyn_dr.variable_names)
    for attr in ("variable_names", "state_variables", "shock_names"):
        left, right = list(getattr(pm_dr, attr)), list(getattr(dyn_dr, attr))
        if len(set(left)) != len(left) or len(set(right)) != len(right) or set(left) != set(right):
            return unavailable(f"{attr} mismatch or duplicate labels: {left} vs {right}")
    if not pm_vars:
        return unavailable("No endogenous variables supplied")

    fields = ["ys", "ghx", "ghu"]
    if order >= 2:
        fields += ["ghxx", "ghxu", "ghuu", "ghs2"]
    if order == 3:
        fields += ["ghxxx", "ghxxu", "ghxuu", "ghuuu", "ghxss", "ghuss"]

    deviations: dict[str, np.ndarray] = {}
    n_x, n_u, n_v = len(pm_dr.state_variables), len(pm_dr.shock_names), len(pm_vars)
    pm_states = list(pm_dr.state_variables)
    dyn_states = list(dyn_dr.state_variables)
    pm_shocks = list(pm_dr.shock_names)
    dyn_shocks = list(dyn_dr.shock_names)

    row_perm = [dyn_vars.index(v) for v in pm_vars]
    state_perm = [dyn_states.index(s) for s in pm_states]
    shock_perm = [dyn_shocks.index(e) for e in pm_shocks]
    axis_info = {"x": (n_x, state_perm), "u": (n_u, shock_perm)}

    for name in fields:
        try:
            left, right = getattr(pm_dr, name), getattr(dyn_dr, name)
            if not left.index.is_unique or not right.index.is_unique:
                raise ValueError(f"{name}: duplicate row labels")
            if set(left.index) != set(pm_vars) or set(right.index) != set(pm_vars):
                raise ValueError(f"{name}: row labels mismatch")
            axes_spec = _FIELD_AXES[name]
            expected_cols = math.prod(axis_info[d][0] for d in axes_spec) if axes_spec else None
            if expected_cols is not None:
                if (
                    not hasattr(left, "columns")
                    or not hasattr(right, "columns")
                    or len(left.columns) != expected_cols
                    or len(right.columns) != expected_cols
                ):
                    raise ValueError(f"{name}: column labels or tensor dimensions mismatch")
                if (
                    left.columns.is_unique
                    and right.columns.is_unique
                    and set(left.columns) == set(right.columns)
                ):
                    left_cols = list(left.columns)
                    a = left.loc[pm_vars, left_cols].to_numpy(dtype=float).reshape(n_v, expected_cols)
                    b = right.loc[pm_vars, left_cols].to_numpy(dtype=float).reshape(n_v, expected_cols)
                else:
                    shape = (n_v, *(axis_info[d][0] for d in axes_spec))
                    a_nd = left.loc[pm_vars].to_numpy(dtype=float).reshape(shape)
                    b_raw = right.loc[pm_vars].to_numpy(dtype=float).reshape(shape)
                    b_nd = b_raw[np.ix_(range(n_v), *(axis_info[d][1] for d in axes_spec))]
                    a = a_nd.reshape(n_v, expected_cols)
                    b = b_nd.reshape(n_v, expected_cols)
            else:
                a = left.loc[pm_vars].to_numpy(dtype=float).reshape(n_v, 1)
                b = right.loc[pm_vars].to_numpy(dtype=float).reshape(n_v, 1)
            if a.shape != b.shape or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
                raise ValueError(f"{name}: incompatible shapes or non-finite values")
            deviations[name] = np.max(np.abs(a - b), axis=1, initial=0.0)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            return unavailable(
                str(exc),
                order2_missing=order == 2 and not hasattr(dyn_dr, "ghxx"),
                order3_missing=order == 3 and not hasattr(dyn_dr, "ghxxx"),
            )

    rows: dict[str, Any] = {f"dev_{k}": v for k, v in deviations.items()}
    rows.update({f"tol_{k}": tolerances[k] for k in fields})
    flags = np.column_stack([deviations[k] <= tolerances[k] for k in fields])
    rows["status"] = np.where(np.all(flags, axis=1), "PASS", "FAIL")
    df_dr = pd.DataFrame(rows, index=pm_vars)
    passed_checks, total_checks = int(flags.sum()), flags.size
    moment_rows: list[dict[str, Any]] = []
    unavailable_moments = False
    excluded: dict[str, list[str]] = {}
    if dyn_moments:
        try:
            if not hasattr(moment_model, "theoretical_moments"):
                raise ValueError("Supplied reference moments cannot be compared to a decision-rule-only object")
            lags = int(np.asarray(dyn_moments.get("autocorr", np.empty((0, 5)))).shape[-1])
            th = _call_theoretical_moments(
                moment_model, lags, pruning=(pruning or order == 3), order=order
            )
            zero_var = _zero_variance_rows(th, pm_vars)
            perm = [dyn_vars.index(v) for v in pm_vars]
            for key, expected in dyn_moments.items():
                expected = np.asarray(expected, dtype=float)
                if key == "mean":
                    actual = (
                        th.moments.loc[pm_vars, "Mean"].to_numpy()
                        if hasattr(th, "moments")
                        else np.asarray(th.mean).reshape(n_v)
                    )
                    expected = expected.reshape(n_v)[perm]
                elif key == "var":
                    actual = (
                        th.covariance.loc[pm_vars, pm_vars].to_numpy()
                        if hasattr(th, "covariance")
                        else np.diag(np.asarray(th.variance).reshape(n_v))
                    )
                    if expected.size == n_v:
                        expected = expected.reshape(n_v)[perm]
                        actual = np.diag(actual)
                    else:
                        expected = expected.reshape(n_v, n_v)[np.ix_(perm, perm)]
                else:
                    actual = th.autocorr.loc[pm_vars].to_numpy()
                    if expected.ndim == 3:
                        expected = np.stack(
                            [np.diag(expected[:, :, j]) for j in range(expected.shape[-1])], axis=1
                        )
                    expected = expected.reshape(n_v, -1)[perm]
                if actual.shape != expected.shape:
                    raise ValueError(f"{key}: moment shape mismatch or non-finite values")
                if key == "autocorr" and zero_var is not None and actual.ndim == 2:
                    undefined = (
                        zero_var & ~np.isfinite(actual).any(axis=1) & ~np.isfinite(expected).any(axis=1)
                    )
                    if undefined.any():
                        excluded[key] = [v for v, u in zip(pm_vars, undefined) if u]
                        actual, expected = actual[~undefined], expected[~undefined]
                if not np.all(np.isfinite(expected)) or not np.all(np.isfinite(actual)):
                    raise ValueError(f"{key}: moment shape mismatch or non-finite values")
                dev = float(np.max(np.abs(actual - expected), initial=0.0))
                ok = dev <= tolerances[key]
                moment_rows.append(
                    {
                        "moment": key,
                        "deviation": dev,
                        "tolerance": tolerances[key],
                        "status": "PASS" if ok else "FAIL",
                    }
                )
                passed_checks += int(ok)
                total_checks += 1
        except (AttributeError, KeyError, TypeError, ValueError, np.linalg.LinAlgError) as exc:
            unavailable_moments = True
            total_checks += 1
            moment_rows.append(
                {"moment": "unavailable", "deviation": np.nan, "status": "UNAVAILABLE", "error": str(exc)}
            )

    # Optional IRF check when reference supplies oo_.irfs and model supports irf / stoch_simul
    irf_status = "NOT_REQUESTED"
    max_dev_irf = 0.0
    if dyn_irfs and hasattr(moment_model, "stoch_simul"):
        try:
            max_h = max(len(arr) for arr in dyn_irfs.values())
            import inspect as _insp

            ss_params = _insp.signature(moment_model.stoch_simul).parameters
            ss_kwargs: dict[str, Any] = {"irf": max_h, "periods": 0}
            if "order" in ss_params:
                ss_kwargs["order"] = order
            sim_out = moment_model.stoch_simul(**ss_kwargs)
            irf_devs: list[float] = []
            for key, ref_arr in dyn_irfs.items():
                if key in sim_out.irfs:
                    pm_arr = np.asarray(sim_out.irfs[key], dtype=float).ravel()
                    # Align impact-at-0 vs impact-at-1 horizon lengths
                    if len(pm_arr) == len(ref_arr) + 1:
                        pm_cmp = pm_arr[: len(ref_arr)]
                    else:
                        pm_cmp = pm_arr[: len(ref_arr)]
                    if len(pm_cmp) == len(ref_arr):
                        irf_devs.append(float(np.max(np.abs(pm_cmp - ref_arr), initial=0.0)))
            if irf_devs:
                max_dev_irf = max(irf_devs)
                irf_ok = max_dev_irf <= tolerances["irfs"]
                passed_checks += int(irf_ok)
                total_checks += 1
                irf_status = "PASS" if irf_ok else "FAIL"
        except Exception:
            irf_status = "UNAVAILABLE"

    covariance_status = "UNAVAILABLE"
    M_ = raw.get("M_") if raw is not None else None
    dyn_cov = M_.get("Sigma_e") if isinstance(M_, dict) else None
    cov_source = (
        pm_model
        if (hasattr(pm_model, "_shock_cov") and not hasattr(pm_model, "shock_cov"))
        else moment_model
    )
    pm_cov = _resolve_shock_covariance(cov_source)
    if dyn_cov is not None and pm_cov is not None:
        try:
            a, b = np.asarray(pm_cov, dtype=float), np.asarray(dyn_cov, dtype=float)
            b = b.reshape(n_u, n_u)[np.ix_(shock_perm, shock_perm)]
            ok = bool(
                a.shape == b.shape
                and np.all(np.isfinite(a))
                and np.all(np.isfinite(b))
                and np.max(np.abs(a - b), initial=0.0) <= tolerances["shock_cov"]
            )
        except (ValueError, TypeError):
            ok = False
        passed_checks += int(ok)
        total_checks += 1
        covariance_status = "PASS" if ok else "FAIL"

    passed = passed_checks == total_checks and not unavailable_moments
    maxima = {k: float(np.max(v, initial=0.0)) for k, v in deviations.items()}
    dev_mom_list: list[float] = [
        float(r["deviation"]) for r in moment_rows if np.isfinite(r.get("deviation", np.nan))
    ]
    max_dev_m = float("nan") if unavailable_moments else (max(dev_mom_list) if dev_mom_list else 0.0)
    return ParityDashboardResult(
        passed=passed,
        score=100.0 * passed_checks / total_checks,
        dr_diff=df_dr,
        moments_diff=pd.DataFrame(moment_rows),
        tolerances=tolerances,
        model_name=model_name,
        total_models=1,
        passed_models=int(passed),
        failed_models=int(not passed),
        max_dev_ghx=maxima["ghx"],
        max_dev_ghu=maxima["ghu"],
        max_dev_ghxx=maxima.get("ghxx", 0.0),
        max_dev_ghs2=maxima.get("ghs2", 0.0),
        max_dev_moments=max_dev_m,
        max_dev_dr=max(maxima.values()),
        details={
            "order": order,
            "status": "UNAVAILABLE" if unavailable_moments else ("PASS" if passed else "FAIL"),
            "runtime_sec": time.perf_counter() - t0,
            "n_vars": n_v,
            "n_states": n_x,
            "n_shocks": n_u,
            "order2_missing": False,
            "order3_missing": False,
            "moments_status": (
                "NOT_REQUESTED"
                if not dyn_moments
                else ("UNAVAILABLE" if unavailable_moments else "COMPARED")
            ),
            "irf_status": irf_status,
            "max_dev_irf": max_dev_irf,
            "covariance_status": covariance_status,
            "max_deviations": maxima,
            "moments_excluded": excluded,
        },
    )


def compare_model_to_dynare(
    mod_path: Any,
    mat_path: str | Path | Mapping[str, Any],
    *,
    order: int = 1,
    tol_dr: float | None = None,
    tol_mom: float | None = None,
    tol: float | Mapping[str, float] | None = None,
    pruning: bool = False,
    defines: Mapping[str, int | float | bool] | None = None,
) -> ParityDashboardResult:
    """Automated parity verification comparing a puremacro model against a Dynare reference."""
    tols = dict(DEFAULT_TOLERANCES)
    if tol is not None:
        tols = _resolve_tolerances(tol)
    if tol_dr is not None:
        for k in (
            "ghx", "ghu", "ghxx", "ghxu", "ghuu", "ghs2",
            "ghxxx", "ghxxu", "ghxuu", "ghuuu", "ghxss", "ghuss",
        ):
            tols[k] = float(tol_dr)
    if tol_mom is not None:
        tols["mean"] = float(tol_mom)
        tols["var"] = float(tol_mom)
        tols["autocorr"] = float(tol_mom)

    return verify_dynare_parity(
        mod_path, mat_path, order=order, tol=tols, pruning=pruning, defines=defines
    )


def run_parity_suite(
    test_dir: str | Path | Sequence[Mapping[str, Any]],
    *,
    dynare_results: Mapping[str, Any] | None = None,
    pattern: str = "*.mod",
    order: int = 1,
    tol: float | Mapping[str, float] | None = None,
    pruning: bool = False,
    defines: Mapping[str, Any] | None = None,
) -> ParityDashboardResult:
    """Run batch parity verification across a directory of ``.mod`` files or an explicit spec list."""
    if order not in (1, 2, 3):
        raise ValueError("Parity suite supports orders 1, 2, and 3 only")
    results: list[ModelParityResult] = []
    suite_name = "suite"

    if isinstance(test_dir, Sequence) and not isinstance(test_dir, (str, bytes, Path)):
        specs: list[dict[str, Any]] = [dict(item) for item in test_dir]
        for item in specs:
            mod_target = item.get("mod_path") if "mod_path" in item else item.get("model")
            item_order = int(item.get("order", order))
            item_pruning = bool(item.get("pruning", pruning))
            item_defines = item.get("defines", defines)
            item_name = str(
                item.get("name")
                or (Path(mod_target).stem if isinstance(mod_target, (str, Path)) else "model")
            )
            reference = item.get("reference")
            if reference is None and dynare_results is not None:
                reference = dynare_results.get(item_name)
            if reference is None:
                results.append(
                    ModelParityResult(
                        model_name=item_name,
                        order=item_order,
                        n_vars=0,
                        n_shocks=0,
                        passed=False,
                        status="UNAVAILABLE",
                        max_dev_ghx=np.nan,
                        max_dev_ghu=np.nan,
                        max_dev_ghxx=np.nan,
                        max_dev_ghs2=np.nan,
                        max_dev_moments=np.nan,
                        max_dev_dr=np.nan,
                        score=0.0,
                        runtime_sec=0.0,
                        details={"error": f"no Dynare reference supplied for {item_name!r}"},
                    )
                )
            else:
                try:
                    res = compare_model_to_dynare(
                        mod_target,
                        reference,
                        order=item_order,
                        tol=tol,
                        pruning=item_pruning,
                        defines=item_defines,
                    )
                    m_res = ModelParityResult(
                        model_name=item_name,
                        order=item_order,
                        n_vars=len(res.dr_diff) if res.dr_diff is not None else 0,
                        n_shocks=res.details.get("n_shocks", 0),
                        passed=res.passed,
                        status=res.details.get("status", "PASS" if res.passed else "FAIL"),
                        max_dev_ghx=res.max_dev_ghx,
                        max_dev_ghu=res.max_dev_ghu,
                        max_dev_ghxx=res.max_dev_ghxx,
                        max_dev_ghs2=res.max_dev_ghs2,
                        max_dev_moments=res.max_dev_moments,
                        max_dev_dr=res.max_dev_dr,
                        score=res.score,
                        runtime_sec=res.details.get("runtime_sec", 0.0),
                        dr_diff=res.dr_diff,
                        moments_diff=res.moments_diff,
                        tolerances=res.tolerances,
                        details=res.details,
                    )
                except Exception as exc:
                    m_res = ModelParityResult(
                        model_name=item_name,
                        order=item_order,
                        n_vars=0,
                        n_shocks=0,
                        passed=False,
                        status="FAIL",
                        max_dev_ghx=np.nan,
                        max_dev_ghu=np.nan,
                        max_dev_ghxx=np.nan,
                        max_dev_ghs2=np.nan,
                        max_dev_moments=np.nan,
                        max_dev_dr=np.nan,
                        score=0.0,
                        runtime_sec=0.0,
                        details={"error": str(exc)},
                    )
                results.append(m_res)
    else:
        root = Path(test_dir)
        suite_name = root.name
        mod_files = sorted(root.glob(pattern)) if root.is_dir() else ([root] if root.is_file() else [])
        references: Mapping[str, Any] = dynare_results or {}

        for mod in mod_files:
            reference = references.get(mod.stem)
            if reference is None:
                results.append(
                    ModelParityResult(
                        model_name=mod.stem,
                        order=order,
                        n_vars=0,
                        n_shocks=0,
                        passed=False,
                        status="UNAVAILABLE",
                        max_dev_ghx=np.nan,
                        max_dev_ghu=np.nan,
                        max_dev_ghxx=np.nan,
                        max_dev_ghs2=np.nan,
                        max_dev_moments=np.nan,
                        max_dev_dr=np.nan,
                        score=0.0,
                        runtime_sec=0.0,
                        details={
                            "error": (
                                f"no Dynare reference supplied for {mod.stem!r}; pass one via "
                                "run_parity_suite(..., dynare_results={'" + mod.stem + "': reference})"
                            )
                        },
                    )
                )
            else:
                try:
                    res = compare_model_to_dynare(
                        mod, reference, order=order, tol=tol, pruning=pruning, defines=defines
                    )
                    m_res = ModelParityResult(
                        model_name=res.model_name,
                        order=order,
                        n_vars=len(res.dr_diff) if res.dr_diff is not None else 0,
                        n_shocks=res.details.get("n_shocks", 0),
                        passed=res.passed,
                        status=res.details.get("status", "PASS" if res.passed else "FAIL"),
                        max_dev_ghx=res.max_dev_ghx,
                        max_dev_ghu=res.max_dev_ghu,
                        max_dev_ghxx=res.max_dev_ghxx,
                        max_dev_ghs2=res.max_dev_ghs2,
                        max_dev_moments=res.max_dev_moments,
                        max_dev_dr=res.max_dev_dr,
                        score=res.score,
                        runtime_sec=res.details.get("runtime_sec", 0.0),
                        dr_diff=res.dr_diff,
                        moments_diff=res.moments_diff,
                        tolerances=res.tolerances,
                        details=res.details,
                    )
                except Exception as exc:
                    m_res = ModelParityResult(
                        model_name=mod.stem,
                        order=order,
                        n_vars=0,
                        n_shocks=0,
                        passed=False,
                        status="FAIL",
                        max_dev_ghx=np.nan,
                        max_dev_ghu=np.nan,
                        max_dev_ghxx=np.nan,
                        max_dev_ghs2=np.nan,
                        max_dev_moments=np.nan,
                        max_dev_dr=np.nan,
                        score=0.0,
                        runtime_sec=0.0,
                        details={"error": str(exc)},
                    )
                results.append(m_res)

    if not results:
        return ParityDashboardResult(
            passed=False,
            score=0.0,
            model_name=suite_name,
            total_models=0,
            passed_models=0,
            failed_models=0,
            details={"message": f"no models matched {pattern!r} under {test_dir}; nothing was verified"},
        )

    total_m = len(results)
    passed_m = sum(1 for r in results if r.passed)
    failed_m = total_m - passed_m
    overall_passed = failed_m == 0
    avg_score = float(np.mean([r.score for r in results]))

    def _safe_max(vals: Any) -> float:
        valid = [float(v) for v in vals if v is not None and not np.isnan(v)]
        return max(valid) if valid else 0.0

    max_ghx = _safe_max(r.max_dev_ghx for r in results)
    max_ghu = _safe_max(r.max_dev_ghu for r in results)
    max_ghxx = _safe_max(r.max_dev_ghxx for r in results)
    max_mom = _safe_max(r.max_dev_moments for r in results)
    max_dr = _safe_max(r.max_dev_dr for r in results)

    return ParityDashboardResult(
        passed=overall_passed,
        score=avg_score,
        total_models=total_m,
        passed_models=passed_m,
        failed_models=failed_m,
        max_dev_ghx=max_ghx,
        max_dev_ghu=max_ghu,
        max_dev_ghxx=max_ghxx,
        max_dev_moments=max_mom,
        max_dev_dr=max_dr,
        results=results,
        model_name=suite_name,
    )
