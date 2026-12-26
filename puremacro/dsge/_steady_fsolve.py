"""Bounded scalar solves inside a Dynare steady-state file.

Only complete solver/guard templates are translated. A licensed/unlicensed
solver pair must describe the same equation with the same starting value.
Both lower to the native scalar solver, which checks convergence and the
absolute residual in addition to preserving the source calibration guard.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Callable, Sequence, cast

import numpy as np

from ._ast import Call, Const, Node, Param

_NAME = r"[a-zA-Z][a-zA-Z0-9_]{0,62}"
_KEYWORDS = {"if", "else", "elseif", "end", "for", "while", "return", "function", "try", "catch"}
_LICENSE = re.compile(r"if\s+~\s*user_has_matlab_license\s*\(\s*'optimization_toolbox'\s*\)")
_STATUS = ("if exitflag==0", "exitflag=1;", "else", "exitflag=-1;", "end")
_PRECISE = ("options=optimoptions('fsolve','TolFun',10e-12,'TolX',10e-12,"
            "'MaxFunctionEvaluations',1000,'display','off');")
_QUIET = "solv_options=optimoptions('fsolve','Display','None');"


def solve_nonlinear_system(
    residual_fn: Callable[[np.ndarray], Sequence[float] | np.ndarray],
    x0: Sequence[float] | np.ndarray,
    *,
    tolf: float = 1e-10,
    tolx: float = 1e-10,
    maxfev: int = 1000,
) -> tuple[np.ndarray, np.ndarray, int, str]:
    """Solve a 1D or N-D nonlinear algebraic system via a pure-SciPy solver cascade.

    Cascades ``hybr`` -> ``lm`` -> ``least_squares(trf)`` -> ``df-sane`` and
    independently certifies the exact unpenalized residual norm ``<= tolf``.
    """
    from collections.abc import Mapping
    from scipy import optimize
    from scipy.optimize import least_squares, root

    seed = np.asarray(x0, dtype=float).ravel()
    if seed.size == 0 or seed.size > 256 or not np.all(np.isfinite(seed)):
        raise ValueError("nonlinear steady-state solver requires 1 to 256 finite starting values")

    eff_tolf = float(max(tolf, 1e-13))
    eff_tolx = float(max(tolx, 1e-13))
    last_good_x = seed.copy()
    last_msg = "did not converge"

    def exact_eval(x_vec: np.ndarray) -> np.ndarray | None:
        arr = np.asarray(x_vec, dtype=float).ravel()
        if not np.all(np.isfinite(arr)):
            return None
        try:
            with np.errstate(all="ignore"):
                raw = residual_fn(arr)
        except (ArithmeticError, ValueError, TypeError, FloatingPointError):
            return None
        arr_out = np.asarray(raw)
        if np.iscomplexobj(arr_out):
            if np.max(np.abs(np.imag(arr_out))) > 1e-12:
                return None
            arr_out = np.real(arr_out)
        f_out = np.asarray(arr_out, dtype=float).ravel()
        if f_out.shape != seed.shape or not np.all(np.isfinite(f_out)):
            return None
        return f_out

    def safe_eval(x_vec: np.ndarray) -> np.ndarray:
        nonlocal last_good_x
        val = exact_eval(x_vec)
        if val is not None:
            if np.max(np.abs(val)) < 1e8:
                last_good_x = np.asarray(x_vec, dtype=float).ravel().copy()
            return val
        diff = np.asarray(x_vec, dtype=float).ravel() - last_good_x
        diff = np.where(np.isfinite(diff), diff, 1.0)
        penalty = 1e6 * (1.0 + np.linalg.norm(diff))
        return np.full(seed.shape, penalty, dtype=float)

    best_x = seed.copy()
    best_f = exact_eval(seed)
    best_err = float(np.max(np.abs(best_f))) if best_f is not None else math.inf
    if best_err <= eff_tolf and best_f is not None:
        return best_x, best_f, 1, "initial guess satisfies tolerance"

    def check_candidate(cand_x: np.ndarray, msg: str) -> bool:
        nonlocal best_x, best_f, best_err, last_msg
        last_msg = msg
        f_cand = exact_eval(cand_x)
        if f_cand is None:
            return False
        err = float(np.max(np.abs(f_cand)))
        if err < best_err:
            best_x = np.asarray(cand_x, dtype=float).ravel().copy()
            best_f = f_cand
            best_err = err
        return best_err <= eff_tolf

    try:
        start_pt = best_x if best_f is not None else seed
        x_fs, info_fs, ier_fs, msg_fs = optimize.fsolve(
            safe_eval,
            start_pt,
            xtol=min(eff_tolf, eff_tolx),
            maxfev=max(400, int(maxfev)),
            full_output=True,
        )
        arr_fs = np.asarray(x_fs, dtype=float).ravel()
        if check_candidate(arr_fs, str(msg_fs)):
            assert best_f is not None
            return best_x, best_f, 1, last_msg
        if ier_fs == 1 and isinstance(info_fs, Mapping) and "fvec" in info_fs:
            claimed = np.asarray(info_fs["fvec"], dtype=float).ravel()
            if (
                claimed.shape == seed.shape
                and np.all(np.isfinite(claimed))
                and float(np.max(np.abs(claimed))) <= eff_tolf
            ):
                f_true = exact_eval(arr_fs)
                true_err = float(np.max(np.abs(f_true))) if f_true is not None else math.inf
                out_f = f_true if f_true is not None else np.full(seed.shape, np.nan, dtype=float)
                return arr_fs, out_f, -1, f"max residual {true_err:g}: {msg_fs}"
    except Exception as exc:
        last_msg = str(exc)

    for method, opts in (
        ("hybr", {"maxfev": max(400, int(maxfev))}),
        ("lm", {"maxiter": max(400, int(maxfev))}),
    ):
        start_pt = best_x if best_f is not None else seed
        try:
            sol = root(safe_eval, start_pt, method=method, tol=min(eff_tolf, eff_tolx), options=opts)
            if check_candidate(sol.x, str(sol.message)):
                assert best_f is not None
                return best_x, best_f, 1, last_msg
        except Exception as exc:
            last_msg = str(exc)

    try:
        start_pt = best_x if best_f is not None else seed
        lsq = least_squares(
            safe_eval,
            start_pt,
            method="trf",
            ftol=1e-14,
            xtol=1e-14,
            gtol=1e-14,
            max_nfev=max(600, int(maxfev)),
        )
        if check_candidate(lsq.x, str(lsq.message)):
            assert best_f is not None
            return best_x, best_f, 1, last_msg
    except Exception as exc:
        last_msg = str(exc)

    try:
        start_pt = best_x if best_f is not None else seed
        sol_df = root(
            safe_eval,
            start_pt,
            method="df-sane",
            tol=eff_tolf,
            options={"maxfev": max(600, int(maxfev))},
        )
        if check_candidate(sol_df.x, str(sol_df.message)):
            assert best_f is not None
            return best_x, best_f, 1, last_msg
    except Exception as exc:
        last_msg = str(exc)

    if best_f is None:
        best_f = np.full(seed.shape, np.nan, dtype=float)
        last_msg = f"fsolve requires a finite real residual ({last_msg})"
    return best_x, best_f, -1, last_msg


def solve_scalar_fzero(
    residual_fn: Callable[[float], float],
    x0_or_bracket: float | Sequence[float] | np.ndarray,
    *,
    tolx: float = 1e-14,
    tolf: float = 1e-9,
    maxfev: int = 1000,
) -> tuple[float, float, int, str]:
    """Pure-SciPy scalar ``fzero`` supporting brackets ``[a, b]`` and scalar seeds ``x0``."""
    from scipy.optimize import brentq, root_scalar

    def try_eval(x: float) -> float | None:
        if not math.isfinite(x):
            return None
        try:
            with np.errstate(all="ignore"):
                v = residual_fn(float(x))
        except (ArithmeticError, ValueError, TypeError, FloatingPointError):
            return None
        if isinstance(v, complex):
            if abs(v.imag) > 1e-12:
                return None
            v = v.real
        val = float(v)
        return val if math.isfinite(val) else None

    arr = np.asarray(x0_or_bracket, dtype=float).ravel()
    if arr.size == 2:
        a, b = float(arr[0]), float(arr[1])
        fa, fb = try_eval(a), try_eval(b)
        if fa is None or fb is None:
            return a, float("nan"), -1, "nonfinite fzero bracket endpoint"
        if abs(fa) <= tolf:
            return a, fa, 1, "converged at bracket endpoint"
        if abs(fb) <= tolf:
            return b, fb, 1, "converged at bracket endpoint"
        if fa * fb > 0:
            return a, fa, -1, "fzero bracket endpoints do not change sign"
        try:
            r = float(brentq(lambda z: float(cast(Any, try_eval(z))), min(a, b), max(a, b), xtol=max(tolx, 1e-15), maxiter=maxfev))
            fr = try_eval(r)
            if fr is not None and abs(fr) <= max(tolf, 1e-9):
                return r, fr, 1, "brentq converged"
        except Exception as exc:
            return a, fa, -1, str(exc)
        return a, fa, -1, "fzero bracket residual exceeded tolerance"

    if arr.size != 1 or not math.isfinite(float(arr[0])):
        raise ValueError("fzero expects a finite scalar seed or 2-element bracket")
    x0 = float(arr[0])
    f0 = try_eval(x0)
    if f0 is not None and abs(f0) == 0.0:
        return x0, f0, 1, "exact initial root"

    if f0 is not None:
        base_scale = abs(x0) if x0 != 0.0 else 1.0
        for i in range(36):
            step = base_scale * 0.01 * (1.6 ** i)
            candidates = [x0 - step, x0 + step]
            if x0 > 0.0 and x0 - step <= 0.0:
                candidates.insert(0, x0 * (0.5 ** (i + 1)))
            for cand in candidates:
                fc = try_eval(cand)
                if fc is None:
                    continue
                if abs(fc) == 0.0:
                    return cand, fc, 1, "exact bracket endpoint"
                if f0 * fc <= 0.0:
                    try:
                        lo, hi = (x0, cand) if x0 < cand else (cand, x0)
                        r = float(
                            brentq(
                                lambda z: float(residual_fn(float(z))),
                                lo,
                                hi,
                                xtol=max(tolx, 1e-15),
                                maxiter=maxfev,
                            )
                        )
                        fr = try_eval(r)
                        if fr is not None and abs(fr) <= max(tolf, 1e-9):
                            return r, fr, 1, "brentq converged"
                    except Exception:
                        continue

    # Secant / multi-method fallback for roots that cannot be bracketed (e.g., even multiplicity or tight domain)
    if f0 is not None:
        x1 = x0 * 1.01 if x0 != 0.0 else 0.01
        if try_eval(x1) is not None:
            try:
                sec = root_scalar(
                    lambda z: float(vz) if (vz := try_eval(z)) is not None else 1e6,
                    x0=x0,
                    x1=x1,
                    method="secant",
                    xtol=max(tolx, 1e-13),
                    maxiter=200,
                )
                if sec.converged:
                    fr = try_eval(float(sec.root))
                    if fr is not None and abs(fr) <= max(tolf, 1e-9):
                        return float(sec.root), fr, 1, "secant converged"
            except Exception:
                pass

    x_vec, f_vec, flag, msg = solve_nonlinear_system(
        lambda v: [float(residual_fn(float(v[0])))],
        [x0],
        tolf=max(tolf, 1e-9),
        tolx=max(tolx, 1e-12),
        maxfev=maxfev,
    )
    if flag == 1 and abs(float(f_vec[0])) <= max(tolf, 1e-9):
        return float(x_vec[0]), float(f_vec[0]), 1, msg
    return float(x_vec[0]), float(f_vec[0]) if np.isfinite(f_vec[0]) else float("nan"), -1, msg


def solve_steady_cascade(
    static_res_fn: Callable[[np.ndarray], np.ndarray],
    y0: Sequence[float] | np.ndarray,
    *,
    tol: float = 1e-10,
    tolf: float | None = None,
    tolx: float | None = None,
    maxit: int = 100,
    homotopy_steps: int = 1,
) -> np.ndarray:
    """Multi-method steady-state solver cascade with damped homotopy fallback."""
    eff_tol = float(tolf if tolf is not None else tol)
    eff_tolx = float(tolx if tolx is not None else eff_tol)
    seed = np.asarray(y0, dtype=float).ravel()
    candidates = [seed]
    if np.any(seed == 0.0):
        candidates.append(np.where(seed == 0.0, 1.0, seed))
        candidates.append(np.where(seed == 0.0, 0.5, seed))
    best_x = seed
    best_res = math.inf
    maxfev = max(600, int(maxit) * max(10, seed.size * 4))

    for cand in candidates:
        x_sol, f_sol, flag, _ = solve_nonlinear_system(
            static_res_fn, cand, tolf=eff_tol, tolx=eff_tolx, maxfev=maxfev
        )
        if np.all(np.isfinite(f_sol)):
            err = float(np.max(np.abs(f_sol)))
            if err < best_res:
                best_res = err
                best_x = x_sol
        if flag == 1 and best_res <= eff_tol:
            return best_x

    # Homotopy damping from initial residual f(y_start) -> 0
    steps = max(int(homotopy_steps), 8)
    for cand in candidates:
        try:
            f_init = np.asarray(static_res_fn(cand), dtype=float).ravel()
        except Exception:
            continue
        if not np.all(np.isfinite(f_init)):
            continue
        curr = cand.copy()
        ok = True
        for s in range(1, steps + 1):
            lam = 1.0 - (s / steps)
            target_offset = lam * f_init
            def _homotopy_res(y: np.ndarray, off: np.ndarray = target_offset) -> np.ndarray:
                return np.asarray(static_res_fn(y), dtype=float).ravel() - off

            curr, f_step, flag, _ = solve_nonlinear_system(
                _homotopy_res,
                curr,
                tolf=max(eff_tol, 1e-8 if s < steps else eff_tol),
                tolx=eff_tolx,
                maxfev=maxfev,
            )
            if flag != 1 and s == steps:
                ok = False
        if ok:
            x_pol, f_pol, flag, _ = solve_nonlinear_system(
                static_res_fn, curr, tolf=eff_tol, tolx=eff_tolx, maxfev=maxfev
            )
            if flag == 1 and np.all(np.isfinite(f_pol)) and float(np.max(np.abs(f_pol))) <= eff_tol:
                return x_pol

    raise ValueError(
        f"Steady-state cascade did not converge to a verified equilibrium "
        f"(residual={best_res:g}, tolerance={eff_tol:g})"
    )


@dataclass(frozen=True, slots=True)
class _Solve(Node):
    variable: str
    residual: Node
    seed: Node
    tolerance: float
    paired: bool

    def variables(self) -> set[tuple[str, int]]:
        return set()

    def parameters(self) -> set[str]:
        return (self.residual.parameters() - {self.variable}) | self.seed.parameters()

    def eval(self, ss, scope):
        def error(x):
            param = float(x[0])
            if not math.isfinite(param):
                raise ValueError("nonfinite fsolve iterate")
            value = self.residual.eval(ss, {**scope, self.variable: param})
            if isinstance(value, complex) or not math.isfinite(value):
                raise ValueError("fsolve requires a finite real residual")
            return [float(value)]

        start = float(self.seed.eval(ss, scope))
        if not math.isfinite(start) or not all(math.isfinite(scope[s]) for s in self.parameters()):
            raise ValueError("nonfinite fsolve input")
        x_sol, f_sol, flag, msg = solve_nonlinear_system(
            error, [start], tolf=self.tolerance, tolx=self.tolerance, maxfev=1000
        )
        res = abs(float(f_sol[0])) if np.isfinite(f_sol[0]) else math.inf
        if flag != 1 or res > self.tolerance:
            raise ValueError(f"fsolve failed (residual {res:g}): {msg}")
        return float(x_sol[0])


def is_fsolve_options(line: str) -> bool:
    """Accept only the display setting, never callbacks or solver switches."""
    return bool(re.fullmatch(
        r"options\s*=\s*optimset\s*\(\s*'[Dd]isplay'\s*,\s*'off'\s*\)\s*;", line))


def _call(line, scalar, solver, lhs, suffix):
    from ._steady_file import _RESERVED

    left, _, right = line.partition("=")
    out = re.fullmatch(lhs, left.strip())
    call = re.fullmatch(rf"\s*{solver}\s*\(\s*@\(\s*({_NAME})\s*\)([^,]+),([^,]+),(.+)\);?", right)
    if not out or not call or not re.fullmatch(suffix, call[4].strip()):
        raise ValueError(f"expected a scalar {solver} with supported options")
    unknown = call[1]
    residual, seed = scalar(call[2]), scalar(call[3])
    if unknown in (_RESERVED | _KEYWORDS) or unknown not in residual.parameters():
        raise ValueError("expected a scalar residual depending on the solver variable")
    return out[1], unknown, residual, seed


def _threshold(value):
    if not re.fullmatch(r"[0-9.eE+-]+", value):
        raise ValueError("expected a numerical guard tolerance")
    limit = float(value)
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("expected a positive finite guard tolerance")
    return Const(limit)


def _postcheck(lines, definitions, scalar, name, precise, offset):
    """Translate the target-error or conditional output guard following a pair."""
    from ._steady_file import _Guard

    if precise:
        # Intermediate calibrated level, then the implied target statistic.
        for _ in range(2):
            match = re.fullmatch(rf"({_NAME})\s*=\s*([^;]+);?", lines.pop(0))
            if not match or match[1] in definitions:
                raise ValueError("expected a distinct scalar calibration")
            definitions[match[1]] = scalar(match[2])
        guard = re.fullmatch(r"if\s+abs\s*\((.+)\)\s*>\s*(\S+)", lines.pop(0))
        if (not guard or not re.fullmatch(r"error\(\s*'[^'%]*'\s*\);?", lines.pop(0))
                or lines.pop(0) != "end"):
            raise ValueError("expected an absolute target error guard")
        error = Call("abs", (scalar(guard[1]),))
        if not error.parameters().intersection(definitions):
            raise ValueError("the target guard must check a solved or calibrated value")
        definitions[f"$guard{offset + len(definitions)}"] = _Guard(error, ">", _threshold(guard[2]))
    else:
        guard = re.fullmatch(r"if\s+([^<]+)<\s*(\S+)", lines.pop(0))
        alias = re.fullmatch(rf"({_NAME})\s*=\s*{name}\s*;", lines.pop(0))
        if (not guard or not alias or alias[1] == name
                or not re.fullmatch(r"else\s+fprintf\(\s*'[^'%]*'\s*\);", lines.pop(0))
                or not re.fullmatch(rf"{alias[1]}\s*=\s*NaN\s*;", lines.pop(0))
                or not re.fullmatch(r"check\s*=\s*1\s*;", lines.pop(0))
                or lines[:2] != ["return", "end"]):
            raise ValueError("expected a guarded scalar output with failure return")
        del lines[:2]
        error = scalar(guard[1])
        if name not in error.parameters():
            raise ValueError("the guard must check the solved value")
        definitions[f"$guard{offset + len(definitions)}"] = _Guard(error, ">=", _threshold(guard[2]))
        definitions[alias[1]] = Param(name)


def consume_fsolve(lines, defs, scalar, *, options=False, protected=frozenset()) -> bool:
    """Consume one checked root block atomically, without running either solver."""
    from ._steady_file import _RESERVED, _compact

    if not lines:
        return False
    pair = _LICENSE.fullmatch(lines[0])
    if not pair and not re.match(r"\[.*?\]\s*=\s*fsolve\b", lines[0]):
        return False

    # Longest accepted form has 16 statements. Do not scan past its guard.
    block = lines[:16]
    size = len(block)
    lhs = rf"\[\s*({_NAME})\s*,\s*fval\s*,\s*exitflag\s*\]"
    tol = 1e-10
    try:
        if pair:
            block.pop(0)
            first = block.pop(0)
            precise = tuple(map(_compact, block[:5])) == _STATUS
            if precise:
                if options:
                    raise ValueError("ambiguous solver options")
                del block[:5]
                tol = 1e-11
            status = "exitflag" if precise else "rc"
            other = _call(first, scalar, "csolve", rf"\[\s*({_NAME})\s*,\s*{status}\s*\]",
                          r"\[\s*\]\s*,\s*1e-6\s*,\s*1000")
            separator, setting = block.pop(0), block.pop(0)
            template = _PRECISE if precise else _QUIET
            if (separator != "else" or not setting.startswith(template.partition("=")[0])
                    or _compact(setting) != template):
                raise ValueError("unsupported solver alternative or optimoptions")
            result = _call(block.pop(0), scalar, "fsolve", lhs if precise else rf"({_NAME})",
                           "options" if precise else "solv_options")
            if block.pop(0) != "end" or result != other:
                raise ValueError("solver branches must agree on the output, equation and seed")
        else:
            result = _call(block.pop(0), scalar, "fsolve", lhs, "options")
            if not options or tuple(map(_compact, block[:4])) != (
                    "if exitflag<1", "check=1;", "return;", "end"):
                raise ValueError("expected declared fsolve options and an exitflag failure return")
            del block[:4]

        name, unknown, residual, seed = result
        root = _Solve(unknown, residual, seed, tol, bool(pair))
        new = {name: root}
        if pair:
            _postcheck(block, new, scalar, name, precise, len(defs))
    except IndexError as exc:
        raise ValueError("incomplete scalar solver block") from exc

    if pair:
        guard_names = {"abs", "error"} if precise else {"fprintf"}
        if guard_names & (protected | defs.keys() | new.keys()):
            raise ValueError("ambiguous name in scalar solver guard")
    if new.keys() & (defs.keys() | _RESERVED | _KEYWORDS):
        raise ValueError("reserved or duplicate scalar solver assignment")
    defs.update(new)
    del lines[:size-len(block)]
    return True
