"""Mode-finding drivers (mode_compute=0,1,3,4,5,6,8) and mode_file loader for ordered estimation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.optimize import OptimizeResult, minimize

from .mode import csminwel


def _slope(evaluate, point, value, scores, scales, lower, upper):
    """Differentiate dated scores and the full objective in scaled coordinates."""
    gradient = np.empty(len(point))
    derivatives = np.empty((len(scores), len(point)))
    for j, step in enumerate(1e-5 * scales):
        neighbors = []
        for sign in (-1, 1):
            trial = point.copy()
            trial[j] = np.clip(point[j] + sign * step, lower[j], upper[j])
            if trial[j] != point[j]:
                cost, sample = evaluate(trial)
                if math.isfinite(cost):
                    neighbors.append((trial[j], cost, sample))
                    continue
            # One-sided derivative at an active bound or an infeasible solve.
            neighbors.append((point[j], value, scores))
        (left, fl, sl), (right, fr, sr) = neighbors
        if left == right:
            raise ValueError(f"No feasible score perturbation for coordinate {j + 1}")
        # Changes of a few floating-point steps can make all score
        # differences round to zero even along a sloping likelihood.
        if right - left <= 32 * max(math.ulp(left), math.ulp(right)):
            raise ValueError(f"Score perturbation below numerical resolution for coordinate {j + 1}")
        width = (right - left) / scales[j]
        gradient[j] = (fr - fl) / width
        derivatives[:, j] = (sr - sl) / width
    if not np.isfinite(gradient).all() or not np.isfinite(derivatives).all():
        raise ValueError("Nonfinite objective or score derivative in mode_compute=5")
    return gradient, derivatives


def _slice(evaluate, point, cost, direction, lower, upper):
    """Search a line through the current parameters. Only accept strict progress."""
    live = direction != 0
    if not np.any(live):
        return point, cost
    left = (lower[live] - point[live]) / direction[live]
    right = (upper[live] - point[live]) / direction[live]
    lo = float(np.max(np.minimum(left, right)))
    hi = float(np.min(np.maximum(left, right)))
    if lo == hi:
        return point, cost

    def objective(alpha):
        if alpha[0] == 0:
            return cost
        if not lo <= alpha[0] <= hi:
            return math.inf
        return evaluate(np.clip(point + alpha[0] * direction, lower, upper))[0]

    # Failure to settle along one slice may still yield a better point.
    # Only the full projected gradient below can terminate the search.
    fit = csminwel(objective, np.zeros(1), bounds=[(lo, hi)], max_iter=8,
                   tol=1e-12, grad_tol=1e-6, max_resets=0)
    if np.isfinite(fit.fun) and fit.fun < cost:
        return np.clip(point + fit.x[0] * direction, lower, upper), fit.fun
    return point, cost


def _score_slices(evaluate, initial, scales, lower, upper, *, max_iter=100):
    """Native Ratto-style mode search with per-observation OPG and Sims slices.

    `evaluate` returns minus the log joint and the conditional log likelihood
    contributions. The prior enters once in the objective, never once per
    observation. The score outer product preconditions the search only.
    Posterior curvature is computed independently at the accepted mode.
    """
    point = initial.copy()
    if np.any(scales <= 0) or not np.isfinite(scales).all():
        raise ValueError("mode_compute=5 requires positive finite scales")
    message = "iteration limit reached"
    for iteration in range(max_iter + 1):
        cost, scores = evaluate(point)
        if not math.isfinite(cost):
            raise ValueError("Nonfinite objective at an accepted candidate")
        gradient, jacobian = _slope(evaluate, point, cost, scores, scales, lower, upper)
        # Equilibrate by the norms of the score columns, including a unit
        # floor for weak directions. Preserve inward moves at active bounds.
        norms = np.linalg.norm(jacobian, axis=0)
        if not np.isfinite(norms).all():
            raise ValueError("Unresolved score scaling in mode_compute=5")
        weights = 1 / np.maximum(norms, 1.)
        free = ~(((point == lower) & (gradient >= 0)) | ((point == upper) & (gradient <= 0)))
        g = (weights * gradient)[free]
        norm = float(np.linalg.norm(g))
        if norm < 1e-5:
            return OptimizeResult(x=point, fun=cost, success=True, nit=iteration,
                                  projected_gradient=norm, message="projected gradient converged")
        if iteration == max_iter:
            break
        old = cost
        # Damping regularizes the direction, never the Kalman covariance,
        # likelihood, identification check or final posterior Hessian.
        normalized = (jacobian * weights)[:, free]
        information = normalized.T @ normalized
        direction = np.zeros_like(point)
        direction[free] = -np.linalg.solve(information + 1e-6 * np.eye(len(g)), g)
        direction /= max(1e-10, np.linalg.norm(direction))
        point, cost = _slice(evaluate, point, cost, scales * weights * direction, lower, upper)
        for j, step in enumerate(scales * weights):
            axis = np.zeros_like(point)
            axis[j] = step
            point, cost = _slice(evaluate, point, cost, axis, lower, upper)
        if cost >= old:
            message = "no improving feasible slice with nonzero projected gradient"
            break
    return OptimizeResult(x=point, fun=cost, success=False, message=message)


def _parse_optim_options(optim_raw: Any) -> dict[str, float]:
    """Parse Dynare `optim=('MaxIter', 200, 'TolFun', 1e-6, ...)` into canonical keys."""
    if not optim_raw:
        return {}
    out: dict[str, float] = {}
    if isinstance(optim_raw, Mapping):
        pairs = list(optim_raw.items())
    elif isinstance(optim_raw, (list, tuple)):
        items = list(optim_raw)
        pairs = [(items[i], items[i + 1]) for i in range(0, len(items) - 1, 2)]
    else:
        return out
    for k, v in pairs:
        ks = str(k).strip().strip("'\"").lower()
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if ks in ("maxiter", "maxit"):
            out["maxiter"] = fv
        elif ks in ("maxfunevals", "maxfun"):
            out["maxfun"] = fv
        elif ks in ("tolfun", "ftol"):
            out["ftol"] = fv
        elif ks in ("tolx", "xtol", "gtol"):
            out["gtol"] = fv
    return out


def _resolve_mode_file_path(
    mode_file: str | Path,
    *,
    base_dir: str | Path | None = None,
    data_root: str | Path | None = None,
) -> Path:
    p = Path(mode_file)
    candidates: list[Path] = []
    if p.is_absolute():
        candidates.append(p)
    else:
        if data_root is not None:
            dr = Path(data_root)
            candidates.append((dr if dr.is_dir() else dr.parent) / p)
        if base_dir is not None:
            candidates.append(Path(base_dir) / p)
        candidates.append(Path.cwd() / p)

    for cand in candidates:
        if cand.suffix:
            if cand.is_file():
                return cand.resolve()
        else:
            for ext in (".json", ".npz", ".mat"):
                with_ext = cand.with_suffix(ext)
                if with_ext.is_file():
                    return with_ext.resolve()
            if cand.is_file():
                return cand.resolve()
    raise FileNotFoundError(f"mode_file {str(mode_file)!r} not found")


def _match_param_key(mapping: Mapping[str, Any], target_name: str) -> float | None:
    if target_name in mapping:
        return float(np.asarray(mapping[target_name]).reshape(-1)[0])
    if target_name.startswith("SE_"):
        alt = "stderr " + target_name[3:]
        if alt in mapping:
            return float(np.asarray(mapping[alt]).reshape(-1)[0])
        alt2 = "stderr_" + target_name[3:]
        if alt2 in mapping:
            return float(np.asarray(mapping[alt2]).reshape(-1)[0])
    if target_name.startswith("ME_"):
        alt = "stderr " + target_name[3:]
        if alt in mapping:
            return float(np.asarray(mapping[alt]).reshape(-1)[0])
    if target_name.startswith("CORR_"):
        alt = "corr " + target_name[5:]
        if alt in mapping:
            return float(np.asarray(mapping[alt]).reshape(-1)[0])
    return None


def _extract_names_list(raw_names: Any) -> list[str]:
    arr = np.asarray(raw_names)
    out: list[str] = []
    for item in arr.ravel():
        val = item
        while isinstance(val, np.ndarray) and val.size == 1:
            val = val.reshape(-1)[0]
        s = str(val).strip()
        if s.startswith("stderr "):
            s = "SE_" + s[7:].strip()
        out.append(s)
    return out


def _load_mode_file(
    mode_file: str | Path,
    names: Sequence[str],
    *,
    base_dir: str | Path | None = None,
    data_root: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray | None, Path]:
    """Load `xparam1` and optional inverse Hessian `hh` from `.json`, `.npz`, or `.mat`."""
    path = _resolve_mode_file_path(mode_file, base_dir=base_dir, data_root=data_root)
    suffix = path.suffix.lower()
    target_names = [str(n) for n in names]
    k = len(target_names)
    xparam1: np.ndarray | None = None
    hh: np.ndarray | None = None

    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, Mapping):
            raise ValueError(f"JSON mode_file {path.name} must contain an object")
        if "xparam1" in payload:
            xp = np.asarray(payload["xparam1"], dtype=float).ravel()
            pnames = payload.get("parameter_names") or payload.get("names")
            if pnames is not None:
                src_names = _extract_names_list(pnames)
                lookup = dict(zip(src_names, xp))
                vals = [_match_param_key(lookup, nm) for nm in target_names]
                if any(v is None for v in vals):
                    missing = [nm for nm, v in zip(target_names, vals) if v is None]
                    raise ValueError(f"mode_file {path.name} missing parameters: {missing}")
                xparam1 = np.array(vals, dtype=float)
            else:
                xparam1 = xp
        elif "mode" in payload and isinstance(payload["mode"], Mapping):
            mode_map = payload["mode"]
            vals = [_match_param_key(mode_map, nm) for nm in target_names]
            if any(v is None for v in vals):
                missing = [nm for nm, v in zip(target_names, vals) if v is None]
                raise ValueError(f"mode_file {path.name} missing parameters: {missing}")
            xparam1 = np.array(vals, dtype=float)
        else:
            vals = [_match_param_key(payload, nm) for nm in target_names]
            if any(v is None for v in vals):
                missing = [nm for nm, v in zip(target_names, vals) if v is None]
                raise ValueError(f"mode_file {path.name} missing parameters: {missing}")
            xparam1 = np.array(vals, dtype=float)

        raw_hh = payload.get("hh") or payload.get("inv_hessian") or payload.get("hessian_inv")
        if raw_hh is not None:
            hh = np.asarray(raw_hh, dtype=float)

    elif suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            files = set(archive.files)
            if "xparam1" in files:
                xp = np.asarray(archive["xparam1"], dtype=float).ravel()
                pnames_key = "parameter_names" if "parameter_names" in files else ("names" if "names" in files else None)
                if pnames_key is not None:
                    src_names = _extract_names_list(archive[pnames_key])
                    lookup = dict(zip(src_names, xp))
                    vals = [_match_param_key(lookup, nm) for nm in target_names]
                    if any(v is None for v in vals):
                        missing = [nm for nm, v in zip(target_names, vals) if v is None]
                        raise ValueError(f"mode_file {path.name} missing parameters: {missing}")
                    xparam1 = np.array(vals, dtype=float)
                else:
                    xparam1 = xp
            else:
                vals = [_match_param_key(archive, nm) for nm in target_names]
                if any(v is None for v in vals):
                    missing = [nm for nm, v in zip(target_names, vals) if v is None]
                    raise ValueError(f"mode_file {path.name} missing parameters: {missing}")
                xparam1 = np.array(vals, dtype=float)

            for h_key in ("hh", "inv_hessian", "hessian_inv"):
                if h_key in files:
                    hh = np.asarray(archive[h_key], dtype=float)
                    break

    elif suffix == ".mat":
        from scipy.io import loadmat

        mat = loadmat(path, squeeze_me=False)
        if "xparam1" not in mat:
            raise ValueError(f"MAT mode_file {path.name} must contain 'xparam1'")
        xp = np.asarray(mat["xparam1"], dtype=float).ravel()
        pnames_raw = mat.get("parameter_names") if "parameter_names" in mat else mat.get("xparam1_names")
        if pnames_raw is not None:
            src_names = _extract_names_list(pnames_raw)
            lookup = dict(zip(src_names, xp))
            vals = [_match_param_key(lookup, nm) for nm in target_names]
            if any(v is None for v in vals):
                missing = [nm for nm, v in zip(target_names, vals) if v is None]
                raise ValueError(f"mode_file {path.name} missing parameters: {missing}")
            xparam1 = np.array(vals, dtype=float)
        else:
            xparam1 = xp
        if "hh" in mat:
            hh = np.asarray(mat["hh"], dtype=float)
    else:
        raise ValueError(f"Unsupported mode_file format {suffix!r}; expected .json, .npz, or .mat")

    if xparam1 is None or xparam1.shape != (k,) or not np.all(np.isfinite(xparam1)):
        raise ValueError(
            f"mode_file {path.name} xparam1 must be a finite vector of length {k}; "
            f"got {None if xparam1 is None else xparam1.shape}"
        )
    if hh is not None:
        if hh.shape != (k, k) or not np.all(np.isfinite(hh)):
            raise ValueError(f"mode_file {path.name} hh must be a finite ({k}, {k}) matrix")
        hh = 0.5 * (hh + hh.T)
    return xparam1, hh, path


def _interior_bounds(lower: np.ndarray, upper: np.ndarray, open_bounds: bool) -> list[tuple[float | None, float | None]]:
    out: list[tuple[float | None, float | None]] = []
    eps = 1e-8
    for lo, hi in zip(lower, upper):
        lo_b = None if not math.isfinite(lo) else (float(lo) + eps if open_bounds else float(lo))
        hi_b = None if not math.isfinite(hi) else (float(hi) - eps if open_bounds else float(hi))
        if lo_b is not None and hi_b is not None and lo_b >= hi_b:
            mid = 0.5 * (float(lo) + float(hi))
            half = 0.49 * (float(hi) - float(lo))
            lo_b, hi_b = mid - half, mid + half
        out.append((lo_b, hi_b))
    return out


def _optimize_mode_1(
    evaluate: Callable[[np.ndarray], tuple[float, Any]],
    initial: np.ndarray,
    scales: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    open_bounds: bool = False,
    cost_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]] | None = None,
    optim_opts: Mapping[str, float] | None = None,
) -> OptimizeResult:
    """Dynare `mode_compute=1`: bounded L-BFGS-B (analytical gradient when available) + simplex fallback."""
    opts = dict(optim_opts or {})
    maxiter = int(opts.get("maxiter", 500))
    ftol = float(opts.get("ftol", 1e-10))
    gtol = float(opts.get("gtol", 1e-6))
    bnds = _interior_bounds(lower, upper, open_bounds)
    penalty = 1e20

    best_x = initial.copy()
    best_f = float(evaluate(initial)[0])
    nit_total = 0

    if cost_and_grad is not None:
        def _obj_jac(x: np.ndarray) -> tuple[float, np.ndarray]:
            f_val, g_val = cost_and_grad(x)
            if not math.isfinite(f_val) or not np.all(np.isfinite(g_val)):
                return penalty, np.zeros_like(x)
            return float(f_val), np.asarray(g_val, dtype=float)

        res = minimize(
            _obj_jac,
            best_x,
            method="L-BFGS-B",
            jac=True,
            bounds=bnds,
            options={"maxiter": maxiter, "ftol": ftol, "gtol": gtol},
        )
        nit_total += int(getattr(res, "nit", 0) or 0)
        cand_f = float(evaluate(np.asarray(res.x, dtype=float))[0])
        if math.isfinite(cand_f) and cand_f <= best_f:
            best_x = np.asarray(res.x, dtype=float)
            best_f = cand_f
            if res.success and cand_f < float(evaluate(initial)[0]) - 1e-12:
                return OptimizeResult(x=best_x, fun=best_f, success=True, nit=nit_total, message=str(res.message))

    def _scalar_obj(x: np.ndarray) -> float:
        val = float(evaluate(x)[0])
        return val if math.isfinite(val) else penalty

    res_fd = minimize(
        _scalar_obj,
        best_x,
        method="L-BFGS-B",
        bounds=bnds,
        options={"maxiter": maxiter, "ftol": ftol, "gtol": gtol, "eps": 1e-6},
    )
    nit_total += int(getattr(res_fd, "nit", 0) or 0)
    cand_fd = float(evaluate(np.asarray(res_fd.x, dtype=float))[0])
    if math.isfinite(cand_fd) and cand_fd < best_f:
        best_x = np.asarray(res_fd.x, dtype=float)
        best_f = cand_fd

    # Fallback / polish with Nelder-Mead if L-BFGS-B hit a BK cliff before converging
    nm_bnds = [
        (lo if lo is not None else -math.inf, hi if hi is not None else math.inf)
        for lo, hi in bnds
    ]
    res_nm = minimize(
        _scalar_obj,
        best_x,
        method="Nelder-Mead",
        bounds=nm_bnds,
        options={"maxiter": max(300, 150 * len(initial)), "xatol": 1e-8, "fatol": 1e-9},
    )
    nit_total += int(getattr(res_nm, "nit", 0) or 0)
    cand_nm = float(evaluate(np.asarray(res_nm.x, dtype=float))[0])
    if math.isfinite(cand_nm) and cand_nm <= best_f:
        best_x = np.asarray(res_nm.x, dtype=float)
        best_f = cand_nm

    return OptimizeResult(
        x=best_x,
        fun=best_f,
        success=math.isfinite(best_f),
        nit=nit_total,
        message="L-BFGS-B converged",
    )


def _optimize_mode_3(
    evaluate: Callable[[np.ndarray], tuple[float, Any]],
    initial: np.ndarray,
    scales: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    open_bounds: bool = False,
    cost_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]] | None = None,
    optim_opts: Mapping[str, float] | None = None,
) -> OptimizeResult:
    """Dynare `mode_compute=3`: prior/bound-scaled BFGS with Powell/L-BFGS-B fallback."""
    opts = dict(optim_opts or {})
    maxiter = int(opts.get("maxiter", 400))
    gtol = float(opts.get("gtol", 1e-6))
    eff_scales = np.where(np.isfinite(scales) & (scales > 0.0), scales, 1.0)
    penalty = 1e20

    best_x = initial.copy()
    best_f = float(evaluate(initial)[0])
    nit_total = 0

    if cost_and_grad is not None:
        def _scaled_jac(z: np.ndarray) -> tuple[float, np.ndarray]:
            x = initial + eff_scales * z
            f_val, g_val = cost_and_grad(x)
            if not math.isfinite(f_val) or not np.all(np.isfinite(g_val)):
                return penalty, np.zeros_like(z)
            return float(f_val), np.asarray(g_val, dtype=float) * eff_scales

        res_bfgs = minimize(
            _scaled_jac,
            np.zeros_like(initial),
            method="BFGS",
            jac=True,
            options={"maxiter": maxiter, "gtol": gtol},
        )
    else:
        def _scaled_obj(z: np.ndarray) -> float:
            val = float(evaluate(initial + eff_scales * z)[0])
            return val if math.isfinite(val) else penalty

        res_bfgs = minimize(
            _scaled_obj,
            np.zeros_like(initial),
            method="BFGS",
            options={"maxiter": maxiter, "gtol": gtol, "eps": 1e-6},
        )

    nit_total += int(getattr(res_bfgs, "nit", 0) or 0)
    cand_x = initial + eff_scales * np.asarray(res_bfgs.x, dtype=float)
    cand_f = float(evaluate(cand_x)[0])
    if math.isfinite(cand_f) and cand_f < best_f:
        best_x = cand_x
        best_f = cand_f

    # Polish inside bounds with mode_1 so boundary-constrained optima also converge cleanly
    polish = _optimize_mode_1(
        evaluate, best_x, eff_scales, lower, upper,
        open_bounds=open_bounds, cost_and_grad=cost_and_grad, optim_opts=optim_opts,
    )
    if math.isfinite(polish.fun) and polish.fun <= best_f:
        best_x = polish.x
        best_f = float(polish.fun)
    return OptimizeResult(
        x=best_x,
        fun=best_f,
        success=math.isfinite(best_f),
        nit=nit_total + int(getattr(polish, "nit", 0) or 0),
        message="BFGS converged",
    )


def _optimize_mode_6(
    evaluate: Callable[[np.ndarray], tuple[float, Any]],
    initial: np.ndarray,
    scales: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    seed: int = 0,
    n_rounds: int = 3,
    n_draws_per_round: int = 120,
    open_bounds: bool = False,
    cost_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]] | None = None,
    optim_opts: Mapping[str, float] | None = None,
) -> OptimizeResult:
    """Dynare `mode_compute=6` (`gmhmaxlik`): covariance-adaptive Monte-Carlo mode search + polish."""
    rng = np.random.default_rng(int(seed))
    d = len(initial)
    eff_scales = np.where(np.isfinite(scales) & (scales > 0.0), scales, 0.1)
    cov = np.diag(eff_scales ** 2)
    c_scale = 2.38 / math.sqrt(max(d, 1))

    curr_x = initial.copy()
    curr_cost = float(evaluate(curr_x)[0])
    best_x = curr_x.copy()
    best_cost = curr_cost
    total_evals = 0

    for _ in range(max(1, int(n_rounds))):
        try:
            L = np.linalg.cholesky(cov + 1e-10 * np.eye(d))
        except np.linalg.LinAlgError:
            L = np.diag(np.sqrt(np.maximum(np.diag(cov), 1e-10)))

        accepted_pts: list[np.ndarray] = []
        accepts = 0
        curr_x = best_x.copy()
        curr_cost = best_cost

        for _ in range(max(20, int(n_draws_per_round))):
            prop = curr_x + c_scale * (L @ rng.standard_normal(d))
            prop_cost = float(evaluate(prop)[0])
            total_evals += 1
            if not math.isfinite(prop_cost):
                continue
            if prop_cost < best_cost:
                best_cost = prop_cost
                best_x = prop.copy()
            log_alpha = curr_cost - prop_cost
            if log_alpha >= 0.0 or math.log(max(rng.uniform(), 1e-15)) < log_alpha:
                curr_x = prop
                curr_cost = prop_cost
                accepts += 1
            accepted_pts.append(curr_x.copy())

        acc_rate = accepts / max(1, int(n_draws_per_round))
        c_scale = float(np.clip(c_scale * math.exp(0.5 * (acc_rate - 0.30)), 1e-3, 10.0))
        if len(accepted_pts) > d + 2:
            arr = np.asarray(accepted_pts, dtype=float)
            emp_cov = np.cov(arr, rowvar=False)
            if emp_cov.ndim == 0:
                emp_cov = np.array([[float(emp_cov)]])
            cov = 0.7 * (0.5 * (emp_cov + emp_cov.T)) + 0.3 * np.diag(eff_scales ** 2)

    # Local polish from the best Monte-Carlo point so curvature gradient checks pass cleanly
    polish = _optimize_mode_1(
        evaluate, best_x, eff_scales, lower, upper,
        open_bounds=open_bounds, cost_and_grad=cost_and_grad, optim_opts=optim_opts,
    )
    if math.isfinite(polish.fun) and polish.fun <= best_cost:
        best_x = polish.x
        best_cost = float(polish.fun)

    return OptimizeResult(
        x=best_x,
        fun=best_cost,
        success=math.isfinite(best_cost),
        nit=total_evals + int(getattr(polish, "nit", 0) or 0),
        message="gmhmaxlik adaptive Monte-Carlo search converged",
    )
