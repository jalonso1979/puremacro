r"""Matrix-free stacked-time Newton-Krylov for perfect-foresight systems.

This module solves the same two-point boundary problem as
:func:`puremacro.dsge.solve_perfect_foresight`,

    F_t(Y) = f(y_{t+1}, y_t, y_{t-1}, eps_t) = 0,      t = 1, ..., T,
    y_0 = y_init (fixed),   y_{T+1} = y_end (fixed terminal state),

without ever assembling the stacked Jacobian. It is a model-agnostic port of an
earlier implementation: the stacked path problem, the inexact Newton loop and its
horizon comparison, the exact finite time-block inverse and a right-preconditioned
LGMRES adapter. What is ported is the structure, written here for any model.

Mathematics
-----------
Stacked Jacobian. With A_t = df_t/dy_{t+1}, B_t = df_t/dy_t and C_t = df_t/dy_{t-1},
the stacked Jacobian J is block tridiagonal in time and its matrix-free action is

    (J v)_t = A_t v_{t+1} + B_t v_t + C_t v_{t-1},   v_0 = v_{T+1} = 0.

:class:`StackedProblem` evaluates the stacked residual and this product from an
analytic per-date ``jvp_fn``, from central differences of the whole stack
(two residual evaluations per product, step h = fd_step * max(1, |Y|_inf) / |v|_inf)
or from a complex step (one complex evaluation, h = 1e-20, no cancellation).

Inexact Newton. At an iterate Y with residual F, find a direction d with

    |J d + F|_2 <= eta |F|_2,    eta = max(eta_min, min(eta_max, sqrt(|F|_inf / s))),

by LGMRES (SciPy, ``inner_m`` = 40, ``outer_k`` = 6, at most ``krylov_maxiter`` = 35
outer iterations) or, when ``krylov_method="gmres"`` is requested explicitly, by
restarted GMRES (there is no automatic GMRES fallback). A direction returned at the
Krylov cap is recorded (``krylov_status > 0`` with its true linear residual) and
still line-searched. ``s`` is the residual scale (``jacobian_scale``, by default
the largest entry of the steady-state blocks, floored at one) that also enters the
convergence test below. The step is bounded in path units,
``step = min(1, max_log_move * max(1, |Y|_inf) / |d|_inf)`` with ``max_log_move`` = 0.75
(an absolute bound of 0.75 whenever |Y|_inf <= 1; the relative form keeps a model
written in levels of order 1e3 or 1e4 converging in the same number of Newton steps;
``None`` disables the bound), and accepted by an Armijo test on the squared residual,
``|F(Y + step d)|_2^2 <= |F(Y)|_2^2 (1 - 1e-4 step)``, halving the step at most
``max_backtracks`` = 23 times (24 trial evaluations). SciPy's LGMRES fires its
callback before each outer residual check, so a direction returned after the
iteration cap was never seen by the callback: the true linear residual
``|J d + F|_2`` of the RETURNED direction is always recomputed in original
coordinates and recorded.

Convergence. A solve is converged when ``|F|_inf <= tol * s`` and the next Newton
direction satisfies ``|d|_inf <= step_tol * max(1, |Y|_inf)``, the scale-aware
rule of :func:`solve_perfect_foresight` (a rescaled system must return the same
path and the untouched initial guess is never returned). ``step_tol=None`` drops
the step test and accepts on the residual alone (with ``jacobian_scale=1.0``, as
soon as ``|F|_inf <= tol``).
When the residual meets ``tol * s`` but the step test cannot be met (a residual at
its noise floor, for instance behind an inner iterative solve), the solve raises
with ``converged_by="step_test_failure"``. Anything else that fails raises
:class:`StackedNewtonError` with the last state attached; ``converged=True`` is
never returned by a failed solve.

Preconditioners. With constant steady-state blocks (A, B, C) the block-Thomas
recursion

    D_1 = B,  U_1 = D_1^{-1} A,  D_t = B - C U_{t-1},  U_t = D_t^{-1} A,
    z_1 = D_1^{-1} r_1,  z_t = D_t^{-1} (r_t - C z_{t-1}),
    x_T = z_T,  x_t = z_t - U_t x_{t+1},

is the exact inverse of J0 = kron(I, B) + kron(S, A) + kron(S', C), S the T x T
upper shift, in O(T n^3) setup and O(T n^2) memory and apply. It is the
Laffargue-Boucekkine-Juillard relaxation written in matrix form. With
``time_block = H`` the same recursion is factored once for H dates and applied to
every block independently (block Jacobi in time; the links between blocks stay
in the outer Jacobian).
``method="splu"`` factors the same sparse matrix with SuperLU instead. The
block-Thomas recursion needs every leading pivot D_t nonsingular, which a
nonsingular stacked matrix does not guarantee (a rank-deficient B is enough to
break it). In floating point such a pivot is rarely exactly zero, so a pivot is
rejected when LAPACK's reciprocal condition estimate falls below ``n * eps``, and
the finished factorization is checked once on a fixed random right-hand side: a
normwise backward error ``|J0 x - r|_inf / (|J0|_inf |x|_inf + |r|_inf)`` above
1e-10 rejects it as well. The named preconditioners of the solver then fall back to
SuperLU, record the fallback in the preconditioner name, and raise
:class:`StackedNewtonError` only when the stacked matrix itself cannot be factored.
:class:`StructuredBlockTridiagonalPreconditioner` is the protocol a model-specific
elimination can implement (per-date diagonal solves and off-diagonal actions, or a
global structured solve). No puremacro module plugs a preconditioner into this
protocol in this release.

Horizon acceptance. ``compare_horizons`` reports max_{t <= periods} |y^T_t - y^2T_t|
against a tolerance (default 1e-5).

Limitations
-----------
No large-scale transition is solved or validated by this module. The exact
block-tridiagonal inverse costs O(T n^2) memory, which is trivial for DSGE sizes
(n up to a few hundred, T in the hundreds) and infeasible for systems with
thousands of unknowns per date, where a structured elimination is mandatory and
none ships. Block structure alone does not establish speed or memory at scale,
and the linear identities above do not by themselves guarantee numerical
accuracy or nonlinear convergence.
"""
from __future__ import annotations

import inspect
import math
import sys
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.optimize
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from puremacro.reports import df_to_latex, df_to_markdown, df_to_typst

__all__ = [
    "StackedProblem",
    "BlockTridiagonalPreconditioner",
    "StructuredBlockTridiagonalPreconditioner",
    "preconditioned_lgmres",
    "solve_stacked_newton_krylov",
    "simulate_stacked_surprise_shocks",
    "compare_horizons",
    "compare_stacked_horizons",
    "StackedNewtonResult",
    "HorizonComparison",
    "StackedNewtonError",
]

# Relative tolerance on the Newton STEP (same constant as perfect_foresight.py).
_STEP_TOL = 1e-10
# Armijo sufficient-decrease constant.
_ARMIJO_C = 1e-4
# Complex-step size (exact to machine precision, no cancellation).
_COMPLEX_STEP = 1e-20
# Errors a trial residual evaluation may raise inside the line search.
_TRIAL_ERRORS = (ValueError, FloatingPointError, ZeroDivisionError, OverflowError,
                 RuntimeError, np.linalg.LinAlgError)
_PRECONDITIONER_NAMES = ("steady_block_tridiagonal", "steady_splu", "steady_ilu",
                         "time_block_jacobi", "current_block_tridiagonal", "current_ilu", "none")
# Auto-sparsity thresholds for block_format="auto".
_AUTO_SPARSE_NVARS_THRESHOLD = 64
_AUTO_SPARSE_DENSITY_CAP = 0.25  # sparsity > 75% (density < 25%)
# Errors a linear solve (Jacobian products, preconditioner applications) may raise
# mid-solve; they end the solve with the last state attached. TypeError is not
# included: it signals a programming error (for instance a complex-unsafe model).
_LINEAR_ERRORS = (ValueError, ArithmeticError, np.linalg.LinAlgError, RuntimeError)
# Normwise backward error above which a finished block-Thomas factorization is rejected.
_THOMAS_BACKWARD_TOL = 1e-10


class _SingularPivotError(ValueError):
    """A leading block-Thomas pivot is singular (the stacked matrix may still be nonsingular)."""


class StackedNewtonError(RuntimeError):
    """A stacked Newton-Krylov solve did not reach the requested tolerance.

    When raised by :func:`solve_stacked_newton_krylov`, ``result`` always carries
    the last state as a :class:`StackedNewtonResult` with ``converged=False`` and
    ``metadata["converged_by"]`` naming the cause (``"iteration_limit"``,
    ``"line_search_failure"``, ``"step_test_failure"``, ``"linear_solve_failure"``,
    ``"nonfinite_direction"`` or ``"preconditioner_failure"``). ``result`` is
    ``None`` only when the error comes from a building block called directly, for
    instance :meth:`StackedProblem.residual` on a nonfinite residual or a
    preconditioner's ``apply`` producing a nonfinite action, or from
    :func:`compare_horizons` on unaccepted inputs.
    """

    def __init__(self, message: str, result: "StackedNewtonResult | None" = None):
        super().__init__(message)
        self.result = result


def _norm_inf(x: np.ndarray) -> float:
    return float(np.max(np.abs(x), initial=0.0))


def _peak_rss_bytes() -> int:
    if sys.platform != "win32":
        try:
            import resource

            rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            if rss > 0:
                return rss if sys.platform == "darwin" else rss * 1024
        except Exception:
            pass
    else:
        try:
            import ctypes
            from ctypes import wintypes

            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _ProcessMemoryCounters()
            pmc.cb = ctypes.sizeof(_ProcessMemoryCounters)
            windll = getattr(ctypes, "windll", None)
            if windll is not None:
                handle = windll.kernel32.GetCurrentProcess()
                if windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                    if int(pmc.PeakWorkingSetSize) > 0:
                        return int(pmc.PeakWorkingSetSize)
        except Exception:
            pass
    import tracemalloc

    if tracemalloc.is_tracing():
        _, peak = tracemalloc.get_traced_memory()
        if peak > 0:
            return int(peak)
    return 1024 * 1024


class _FrozenRecord(dict):
    """A ``dict`` whose contents cannot change after construction (one linear-history record).

    It stays a real ``dict`` (JSON-serializable, picklable, equal to a plain dict
    with the same items); ``dict(record)`` gives a mutable copy.
    """

    __slots__ = ()

    def _refuse(self, *args: Any, **kwargs: Any):
        raise TypeError("linear_history records are read-only; copy one with dict(record)")

    __setitem__ = __delitem__ = __ior__ = _refuse
    clear = pop = popitem = setdefault = update = _refuse

    def copy(self) -> dict:
        return dict(self)

    def __reduce__(self):
        return (type(self), (dict(self),))


def _readonly(a: np.ndarray, dtype=float) -> np.ndarray:
    out = np.array(a, dtype=dtype, copy=True)
    out.flags.writeable = False
    return out


def _check_positive_int(value: Any, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


def _check_positive_float(value: Any, name: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}") from exc
    if not np.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return out


def _mcp_date_transform(
    yc: np.ndarray,
    f_val: np.ndarray,
    mcp_specs: Sequence[tuple[int, int, float, str, float | None, float | None, str]],
    *,
    smoothing: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]]:
    """Evaluate Fischer-Burmeister MCP residuals, Clarke row multipliers and active-set tags."""
    f_mcp = f_val.copy()
    m = len(mcp_specs)
    c_v = np.zeros(m, dtype=float)
    c_f = np.ones(m, dtype=float)
    tags: list[str] = []
    inv_sqrt2_comp = 1.0 - 1.0 / math.sqrt(2.0)
    mu_sq = 2.0 * float(smoothing) * float(smoothing) if smoothing > 0.0 else 0.0
    for k, (v_idx, e_idx, s_sign, kind, lb_val, ub_val, _) in enumerate(mcp_specs):
        val = float(yc[v_idx])
        fe = float(f_val[e_idx])
        if kind == "PINNED":
            assert lb_val is not None
            f_mcp[e_idx] = val - lb_val
            c_v[k] = 1.0
            c_f[k] = 0.0
            tags.append("PINNED")
        elif kind == "LOWER":
            assert lb_val is not None
            a = val - lb_val
            b = s_sign * fe
            hyp = math.sqrt(a * a + b * b + mu_sq) if mu_sq > 0.0 else math.hypot(a, b)
            f_mcp[e_idx] = a + b - hyp
            da = 1.0 - a / hyp if hyp >= 1e-15 else inv_sqrt2_comp
            db = 1.0 - b / hyp if hyp >= 1e-15 else inv_sqrt2_comp
            c_v[k] = da
            c_f[k] = db * s_sign
            tags.append("ACTIVE_LOWER" if a <= b else "FREE")
        elif kind == "UPPER":
            assert ub_val is not None
            a = ub_val - val
            b = -s_sign * fe
            hyp = math.sqrt(a * a + b * b + mu_sq) if mu_sq > 0.0 else math.hypot(a, b)
            f_mcp[e_idx] = a + b - hyp
            da = 1.0 - a / hyp if hyp >= 1e-15 else inv_sqrt2_comp
            db = 1.0 - b / hyp if hyp >= 1e-15 else inv_sqrt2_comp
            c_v[k] = -da
            c_f[k] = -db * s_sign
            tags.append("ACTIVE_UPPER" if a <= b else "FREE")
        elif kind == "TWO_SIDED":
            assert lb_val is not None and ub_val is not None
            a_u = ub_val - val
            b_u = -s_sign * fe
            hyp_u = math.sqrt(a_u * a_u + b_u * b_u + mu_sq) if mu_sq > 0.0 else math.hypot(a_u, b_u)
            dau = 1.0 - a_u / hyp_u if hyp_u >= 1e-15 else inv_sqrt2_comp
            dbu = 1.0 - b_u / hyp_u if hyp_u >= 1e-15 else inv_sqrt2_comp
            phi_u = a_u + b_u - hyp_u
            a_l = val - lb_val
            b_l = -phi_u
            hyp_l = math.sqrt(a_l * a_l + b_l * b_l + mu_sq) if mu_sq > 0.0 else math.hypot(a_l, b_l)
            dal = 1.0 - a_l / hyp_l if hyp_l >= 1e-15 else inv_sqrt2_comp
            dbl = 1.0 - b_l / hyp_l if hyp_l >= 1e-15 else inv_sqrt2_comp
            f_mcp[e_idx] = a_l + b_l - hyp_l
            c_f[k] = dbl * dbu * s_sign
            c_v[k] = dal + dbl * dau
            if a_l <= b_l:
                tags.append("ACTIVE_LOWER")
            elif a_u <= b_u:
                tags.append("ACTIVE_UPPER")
            else:
                tags.append("FREE")
        else:
            c_v[k] = 0.0
            c_f[k] = 1.0
            tags.append("FREE")
    return f_mcp, c_v, c_f, tuple(tags)


def _greedy_column_coloring(ii: np.ndarray, jj: np.ndarray, n: int) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Distance-1 greedy column coloring of a sparse incidence pattern ``(ii, jj)``."""
    if len(ii) == 0:
        return [], [], []
    row_cols: list[list[int]] = [[] for _ in range(n)]
    col_entries: list[list[int]] = [[] for _ in range(n)]
    for k in range(len(ii)):
        r = int(ii[k])
        c = int(jj[k])
        row_cols[r].append(c)
        col_entries[c].append(k)
    active_cols = [c for c in range(n) if col_entries[c]]
    neighbors: dict[int, set[int]] = {c: set() for c in active_cols}
    for cols_in_row in row_cols:
        if len(cols_in_row) > 1:
            for c in cols_in_row:
                neighbors[c].update(cols_in_row)
    for c in active_cols:
        neighbors[c].discard(c)
    order = sorted(active_cols, key=lambda c: len(neighbors[c]), reverse=True)
    color_of: dict[int, int] = {}
    n_colors = 0
    for c in order:
        used = {color_of[nb] for nb in neighbors[c] if nb in color_of}
        col_color = 0
        while col_color in used:
            col_color += 1
        color_of[c] = col_color
        n_colors = max(n_colors, col_color + 1)
    groups_cols: list[list[int]] = [[] for _ in range(n_colors)]
    groups_entry_idx: list[list[int]] = [[] for _ in range(n_colors)]
    groups_entry_col: list[list[int]] = [[] for _ in range(n_colors)]
    for c in active_cols:
        g = color_of[c]
        groups_cols[g].append(c)
        for k in col_entries[c]:
            groups_entry_idx[g].append(k)
            groups_entry_col[g].append(c)
    return (
        [np.asarray(gc, dtype=int) for gc in groups_cols],
        [np.asarray(ge, dtype=int) for ge in groups_entry_idx],
        [np.asarray(gco, dtype=int) for gco in groups_entry_col],
    )


def _compile_user_mcp_specs(
    mcp: bool,
    mcp_bounds: Mapping[str | int, tuple[float | None, float | None]] | None,
    mcp_equations: Mapping[str | int, int | tuple[int, float]] | None,
    variable_names: tuple[str, ...],
    steady_column_fn: Callable[[int], np.ndarray],
) -> tuple[tuple[int, int, float, str, float | None, float | None, str], ...]:
    """Compile user-level ``mcp_bounds`` / ``mcp_equations`` into internal ``mcp_specs``."""
    if mcp_equations is not None and not mcp_bounds:
        raise ValueError("mcp_equations requires mcp_bounds")
    is_mcp = bool(mcp or (mcp_bounds is not None and len(mcp_bounds) > 0))
    if not is_mcp or not mcp_bounds:
        return ()
    if mcp_equations is not None and set(mcp_equations) != set(mcp_bounds):
        raise ValueError("mcp_equations must map exactly the variables in mcp_bounds")
    n_vars = len(variable_names)
    specs: list[tuple[int, int, float, str, float | None, float | None, str]] = []
    for k, b_tuple in mcp_bounds.items():
        if isinstance(k, (int, np.integer)) and not isinstance(k, bool):
            v_idx = int(k)
        else:
            k_str = str(k)
            if k_str in variable_names:
                v_idx = variable_names.index(k_str)
            else:
                raise ValueError(f"MCP variable {k!r} not in variable_names {variable_names}")
        if not 0 <= v_idx < n_vars:
            raise ValueError(f"MCP variable index {v_idx} is outside 0..{n_vars - 1}")
        if not isinstance(b_tuple, Sequence) or len(b_tuple) != 2:
            raise ValueError("MCP bounds must be (lower, upper) pairs")
        lb_val = None if b_tuple[0] is None else float(b_tuple[0])
        ub_val = None if b_tuple[1] is None else float(b_tuple[1])
        if (
            (lb_val is not None and not np.isfinite(lb_val))
            or (ub_val is not None and not np.isfinite(ub_val))
            or (lb_val is not None and ub_val is not None and lb_val > ub_val)
        ):
            raise ValueError("MCP bounds must be finite and ordered")
        explicit = mcp_equations.get(k) if mcp_equations is not None else None
        if explicit is not None:
            if isinstance(explicit, bool):
                raise ValueError("MCP mapping row cannot be a boolean")
            if isinstance(explicit, (int, np.integer)):
                e_idx, s_sign = int(explicit), 1.0
            else:
                e_idx, s_sign = int(explicit[0]), float(explicit[1])
            if not 0 <= e_idx < n_vars or s_sign not in (-1.0, 1.0):
                raise ValueError("MCP mapping requires a valid row and a sign of +1 or -1")
        else:
            col = np.asarray(steady_column_fn(v_idx), dtype=float).ravel()
            if abs(col[v_idx]) > 1e-5:
                e_idx = v_idx
                s_sign = 1.0 if col[e_idx] >= 0.0 else -1.0
            else:
                e_idx = int(np.argmax(np.abs(col)))
                s_sign = 1.0 if col[e_idx] >= 0.0 else -1.0
        if any(spec[1] == e_idx for spec in specs):
            raise ValueError("Each MCP condition must map to a distinct equation")
        if lb_val is not None and ub_val is not None and abs(lb_val - ub_val) < 1e-12:
            kind = "PINNED"
        elif lb_val is not None and ub_val is None:
            kind = "LOWER"
        elif lb_val is None and ub_val is not None:
            kind = "UPPER"
        elif lb_val is not None and ub_val is not None:
            kind = "TWO_SIDED"
        else:
            kind = "NONE"
        specs.append((v_idx, e_idx, s_sign, kind, lb_val, ub_val, str(k)))
    return tuple(specs)


# ---------------------------------------------------------------------------
# Stacked residual and Jacobian-vector products
# ---------------------------------------------------------------------------
class StackedProblem:
    """Stacked residual and matrix-free Jacobian action of a perfect-foresight system.

    Parameters
    ----------
    equations_fn : callable
        ``equations_fn(y_next, y_curr, y_prev, eps_t) -> array_like (n_vars,)``,
        the same signature as the callable path of :func:`solve_perfect_foresight`.
    y_init, y_end : array_like (n_vars,)
        Fixed predetermined state y_0 and fixed terminal state y_{T+1}.
    exogenous_path : array_like, optional
        Exogenous values by date, shape ``(T,)`` or ``(T, n_eps)``. When omitted,
        ``n_periods`` is required and every date receives ``0.0``.
    n_periods : int, optional
        Horizon T. When omitted, every row of ``exogenous_path`` is an interior
        date (T = its length). When given, a path of exactly ``T + 2`` rows (the
        :func:`solve_perfect_foresight` layout that includes both boundary rows) is
        trimmed to rows ``1..T`` and a longer one is truncated to its first T rows;
        pass ``n_periods`` whenever the path carries boundary rows, otherwise
        every shock lands one date later.
    jvp_fn : callable, optional
        Analytic per-date Jacobian-vector product
        ``jvp_fn(y_next, y_curr, y_prev, eps_t, v_next, v_curr, v_prev) -> (n_vars,)``.
    blocks_fn : callable, optional
        Analytic per-date blocks ``blocks_fn(y_next, y_curr, y_prev, eps_t) -> (A, B, C)``
        with A = df/dy_next, B = df/dy_curr, C = df/dy_prev.
    jvp_method : {"central", "complex"}
        Finite-difference rule for the stacked product when ``jvp_fn`` and
        ``stacked_jvp_factory`` are absent, and for ``date_blocks`` when
        ``blocks_fn`` is absent. ``"complex"`` requires a complex-safe ``equations_fn``.
    stacked_jvp_factory : callable, optional
        ``stacked_jvp_factory(Y_flat) -> Callable[[v], J v]`` overriding the whole
        stacked product (used by models with batched per-policy derivatives).
    variable_names : sequence of str, optional
    fd_step : float, default 1e-7
        Relative central-difference step.
    steady_exogenous : array_like, optional
        Exogenous values used by :meth:`steady_blocks`; default the last row of
        the exogenous path (the terminal policy is held).

    Notes
    -----
    Stacking conventions match :func:`solve_perfect_foresight`: date t of the
    flat vector occupies ``Y[t*n_vars:(t+1)*n_vars]``, y_prev at t = 0 is
    ``y_init`` and y_next at t = T-1 is ``y_end``, so the product uses
    v_prev = 0 at the first date and v_next = 0 at the last date.

    A model whose date-t residual also needs next date's exogenous values packs both
    into each row, ``exogenous_path[t] = (eps_t, eps_{t+1})`` with the last row repeating
    ``eps_T``. Packing the values themselves, rather than a date index, keeps the
    held-exogenous rule of :func:`compare_horizons` meaningful.
    """

    def __init__(self, equations_fn: Callable, y_init: Any, y_end: Any,
                 exogenous_path: Any = None, *, n_periods: int | None = None,
                 jvp_fn: Callable | None = None, blocks_fn: Callable | None = None,
                 sparse_blocks_fn: Callable | None = None,
                 jvp_method: str = "central", stacked_jvp_factory: Callable | None = None,
                 variable_names: Sequence[str] | None = None, fd_step: float = 1e-7,
                 steady_exogenous: Any = None, terminal_policy: Callable | None = None,
                 terminal_jacobian: Callable | None = None,
                 mcp: bool = False,
                 mcp_bounds: Mapping[str | int, tuple[float | None, float | None]] | None = None,
                 mcp_equations: Mapping[str | int, int | tuple[int, float]] | None = None,
                 mcp_smoothing: float = 0.0,
                 mcp_specs: Sequence[tuple[int, int, float, str, float | None, float | None, str]] | None = None,
                 block_format: str = "auto",
                 sparsity_pattern: Sequence[tuple[Any, Any]] | None = None):
        if not callable(equations_fn):
            raise TypeError("equations_fn must be callable")
        for name, value in (("jvp_fn", jvp_fn), ("blocks_fn", blocks_fn),
                            ("sparse_blocks_fn", sparse_blocks_fn),
                            ("stacked_jvp_factory", stacked_jvp_factory),
                            ("terminal_policy", terminal_policy),
                            ("terminal_jacobian", terminal_jacobian)):
            if value is not None and not callable(value):
                raise TypeError(f"{name} must be callable or None")
        if terminal_jacobian is not None and terminal_policy is None:
            raise ValueError("terminal_jacobian requires terminal_policy")
        if block_format not in ("auto", "sparse", "dense"):
            raise ValueError(f"unknown block_format {block_format!r}; expected 'auto', 'sparse' or 'dense'")
        mcp_smoothing_val = float(mcp_smoothing)
        if not np.isfinite(mcp_smoothing_val) or mcp_smoothing_val < 0.0:
            raise ValueError("mcp_smoothing must be a finite nonnegative float")
        if mcp_specs is not None and mcp_bounds is not None:
            raise ValueError("pass either mcp_bounds or mcp_specs, not both")
        y0 = np.asarray(y_init, dtype=float).ravel()
        yT = np.asarray(y_end, dtype=float).ravel()
        if y0.size == 0:
            raise ValueError("y_init must contain at least one variable")
        if yT.shape != y0.shape:
            raise ValueError(f"Dimension mismatch: len(y_end)={yT.size} != len(y_init)={y0.size}")
        if not (np.isfinite(y0).all() and np.isfinite(yT).all()):
            raise ValueError("y_init and y_end must be finite")
        if exogenous_path is None:
            if n_periods is None:
                raise ValueError("n_periods is required when exogenous_path is None")
            T = _check_positive_int(n_periods, "n_periods")
            exo = np.zeros(T, dtype=float)
        else:
            exo = np.asarray(exogenous_path, dtype=float)
            if exo.ndim == 0 or exo.shape[0] == 0:
                raise ValueError("exogenous_path must have at least one date")
            if n_periods is None:
                T = int(exo.shape[0])
            else:
                T = _check_positive_int(n_periods, "n_periods")
                if exo.shape[0] == T + 2:
                    exo = exo[1:T + 1]
                elif exo.shape[0] >= T:
                    exo = exo[:T]
                else:
                    raise ValueError(
                        f"exogenous_path length ({exo.shape[0]}) must be at least n_periods ({T})")
            if not np.isfinite(exo).all():
                raise ValueError("exogenous_path must be finite")
        if jvp_method not in ("central", "complex"):
            raise ValueError(f"unknown jvp_method {jvp_method!r}; expected 'central' or 'complex'")
        self._fd_step = _check_positive_float(fd_step, "fd_step")
        n = int(y0.size)
        if variable_names is None:
            names = tuple(f"y_{i}" for i in range(n))
        else:
            names = tuple(str(v) for v in variable_names)
            if len(names) != n:
                raise ValueError(f"variable_names has {len(names)} entries for {n} variables")
        if steady_exogenous is None:
            steady_eps = np.array(exo[-1], dtype=float, copy=True)
        else:
            steady_eps = np.asarray(steady_exogenous, dtype=float)
            if steady_eps.shape != np.shape(exo[-1]):
                raise ValueError("steady_exogenous must have the shape of one exogenous row")
        self._equations = equations_fn
        self._jvp_fn = jvp_fn
        self._blocks_fn = blocks_fn
        self._sparse_blocks_fn = sparse_blocks_fn
        self._factory = stacked_jvp_factory
        self._fd_rule = jvp_method
        self._terminal_policy = terminal_policy
        self._terminal_jacobian = terminal_jacobian
        self._block_format = block_format
        self._mcp_smoothing = mcp_smoothing_val
        self._symbolic = (
            getattr(getattr(blocks_fn, "__self__", None), "_symbolic_jacobian", None)
            or getattr(blocks_fn, "_symbolic_jacobian", None)
            or getattr(getattr(sparse_blocks_fn, "__self__", None), "_symbolic_jacobian", None)
            or getattr(getattr(jvp_fn, "__self__", None), "_symbolic_jacobian", None)
        )
        self._sparsity_pattern: tuple[tuple[np.ndarray, np.ndarray], ...] | None = None
        self._pattern_coloring: tuple[tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]], ...] | None = None
        if sparsity_pattern is not None:
            if len(sparsity_pattern) != 3:
                raise ValueError(
                    "sparsity_pattern must contain 3 (rows, cols) index pairs or (n_vars, n_vars) masks for (A, B, C)"
                )
            parsed_pat = []
            parsed_col = []
            for entry in sparsity_pattern:
                entry_any: Any = entry
                if sp.issparse(entry_any):
                    coo = entry_any.tocoo()
                    if coo.shape != (n, n):
                        raise ValueError(f"sparsity_pattern sparse mask must have shape ({n}, {n}), got {coo.shape}")
                    ii_arr = np.asarray(coo.row, dtype=int).ravel()
                    jj_arr = np.asarray(coo.col, dtype=int).ravel()
                elif isinstance(entry_any, np.ndarray) and entry_any.ndim == 2 and entry_any.shape == (n, n):
                    ii_nz, jj_nz = np.nonzero(entry_any)
                    ii_arr = np.asarray(ii_nz, dtype=int).ravel()
                    jj_arr = np.asarray(jj_nz, dtype=int).ravel()
                else:
                    ii_raw, jj_raw = entry_any
                    ii_arr = np.asarray(ii_raw, dtype=int).ravel()
                    jj_arr = np.asarray(jj_raw, dtype=int).ravel()
                if ii_arr.shape != jj_arr.shape:
                    raise ValueError("sparsity_pattern row and col arrays must have matching lengths")
                if len(ii_arr) and (ii_arr.min() < 0 or ii_arr.max() >= n or jj_arr.min() < 0 or jj_arr.max() >= n):
                    raise ValueError(f"sparsity_pattern indices outside 0..{n - 1}")
                parsed_pat.append((_readonly(ii_arr, dtype=int), _readonly(jj_arr, dtype=int)))
                parsed_col.append(_greedy_column_coloring(ii_arr, jj_arr, n))
            self._sparsity_pattern = tuple(parsed_pat)
            self._pattern_coloring = tuple(parsed_col)
        self._y_init = _readonly(y0)
        self._y_end = _readonly(yT)
        self._exo = _readonly(exo)
        self._steady_eps = _readonly(steady_eps)
        self._names = names
        self._n_vars = n
        self._T = T
        if mcp_specs is not None:
            self._mcp_specs = tuple(mcp_specs)
        elif mcp or mcp_bounds:
            def _steady_b_col(col_j: int) -> np.ndarray:
                h = 1e-6 * max(1.0, abs(float(self._y_end[col_j])))
                yp_c = self._y_end.copy()
                ym_c = self._y_end.copy()
                yp_c[col_j] += h
                ym_c[col_j] -= h
                fp = self._evaluate(self._y_end, yp_c, self._y_end, self._steady_eps, 0, float)
                fm = self._evaluate(self._y_end, ym_c, self._y_end, self._steady_eps, 0, float)
                return (fp - fm) / (2.0 * h)

            self._mcp_specs = _compile_user_mcp_specs(
                mcp, mcp_bounds, mcp_equations, names, _steady_b_col
            )
        else:
            self._mcp_specs = ()
        self._mcp_v_indices = np.array([int(s[0]) for s in self._mcp_specs], dtype=int)
        self._mcp_e_indices = np.array([int(s[1]) for s in self._mcp_specs], dtype=int)
        self._cache_x: np.ndarray | None = None
        self._cache_f_raw: np.ndarray | None = None
        self._cache_f: np.ndarray | None = None
        self._cache_mcp_cv: np.ndarray | None = None
        self._cache_mcp_cf: np.ndarray | None = None
        self._cache_active_set: tuple[tuple[str, ...], ...] = ()
        self._steady_blocks: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._steady_sparse_blocks: tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix] | None = None
        self._effective_block_format: str | None = None
        self.operator_builds: int = 0
        self.jvp_evaluations: int = 0
        self.active_set_invalidations: int = 0

    # -- geometry ---------------------------------------------------------
    @property
    def n_vars(self) -> int:
        """Number of endogenous variables per date."""
        return self._n_vars

    @property
    def n_periods(self) -> int:
        """Horizon T."""
        return self._T

    @property
    def n(self) -> int:
        """Number of stacked unknowns, T * n_vars."""
        return self._T * self._n_vars

    @property
    def y_init(self) -> np.ndarray:
        """Fixed predetermined state y_0 (read-only)."""
        return self._y_init

    @property
    def y_end(self) -> np.ndarray:
        """Fixed terminal state y_{T+1} (read-only)."""
        return self._y_end

    @property
    def exogenous_path(self) -> np.ndarray:
        """Exogenous values by interior date (read-only)."""
        return self._exo

    @property
    def steady_exogenous(self) -> np.ndarray:
        """Exogenous values used for the steady-state blocks (read-only)."""
        return self._steady_eps

    @property
    def variable_names(self) -> tuple[str, ...]:
        """Names of the endogenous variables, in stacking order."""
        return self._names

    @property
    def has_mcp(self) -> bool:
        """True when complementarity row specifications are attached."""
        return bool(self._mcp_specs)

    @property
    def has_terminal_policy(self) -> bool:
        """True when a state-dependent terminal policy replaces the fixed terminal state."""
        return self._terminal_policy is not None

    @property
    def block_format(self) -> str:
        """Requested per-date Jacobian block storage mode ('auto', 'sparse' or 'dense')."""
        return self._block_format

    @property
    def effective_block_format(self) -> str:
        """Resolved block storage mode ('sparse' when n_vars >= 64 or steady sparsity > 75%)."""
        if self._effective_block_format is not None:
            return self._effective_block_format
        if self._block_format in ("sparse", "dense"):
            self._effective_block_format = self._block_format
            return self._effective_block_format
        if self._n_vars >= _AUTO_SPARSE_NVARS_THRESHOLD or self._sparse_blocks_fn is not None or self._sparsity_pattern is not None:
            self._effective_block_format = "sparse"
            return "sparse"
        if self._symbolic is not None:
            nnz_total = sum(len(ii) for ii, _ in self._symbolic.pattern)
            density = nnz_total / float(3 * max(1, self._n_vars * self._n_vars))
            self._effective_block_format = "sparse" if density < _AUTO_SPARSE_DENSITY_CAP else "dense"
            return self._effective_block_format
        A_sp, B_sp, C_sp = self.steady_sparse_blocks()
        density = (A_sp.nnz + B_sp.nnz + C_sp.nnz) / float(3 * max(1, self._n_vars * self._n_vars))
        self._effective_block_format = "sparse" if density < _AUTO_SPARSE_DENSITY_CAP else "dense"
        return self._effective_block_format

    @property
    def steady_block_sparsity(self) -> float:
        """Fraction of zero entries across steady-state (A, B, C) blocks in [0, 1]."""
        A_sp, B_sp, C_sp = self.steady_sparse_blocks()
        total = float(3 * max(1, self._n_vars * self._n_vars))
        return float(max(0.0, 1.0 - (A_sp.nnz + B_sp.nnz + C_sp.nnz) / total))

    def with_mcp(
        self,
        *,
        mcp: bool = True,
        mcp_bounds: Mapping[str | int, tuple[float | None, float | None]] | None = None,
        mcp_equations: Mapping[str | int, int | tuple[int, float]] | None = None,
        mcp_smoothing: float | None = None,
    ) -> "StackedProblem":
        """Return a shallow clone of this problem with user MCP bounds attached."""
        return StackedProblem(
            self._equations,
            self._y_init,
            self._y_end,
            self._exo,
            jvp_fn=self._jvp_fn,
            blocks_fn=self._blocks_fn,
            sparse_blocks_fn=self._sparse_blocks_fn,
            jvp_method=self._fd_rule,
            stacked_jvp_factory=self._factory,
            variable_names=self._names,
            fd_step=self._fd_step,
            steady_exogenous=self._steady_eps,
            terminal_policy=self._terminal_policy,
            terminal_jacobian=self._terminal_jacobian,
            mcp=mcp,
            mcp_bounds=mcp_bounds,
            mcp_equations=mcp_equations,
            mcp_smoothing=self._mcp_smoothing if mcp_smoothing is None else mcp_smoothing,
            block_format=self._block_format,
            sparsity_pattern=self._sparsity_pattern,
        )

    @property
    def jvp_method(self) -> str:
        """Effective Jacobian-vector rule: 'stacked_factory', 'analytic', 'central' or 'complex'."""
        if self._factory is not None:
            return "stacked_factory"
        if self._jvp_fn is not None:
            return "analytic"
        return self._fd_rule

    def reshape(self, Y_flat: Any) -> np.ndarray:
        """Return ``Y`` as a ``(T, n_vars)`` array, validating its size."""
        Y = np.asarray(Y_flat)
        if Y.size != self.n:
            raise ValueError(f"path has {Y.size} entries, expected {self.n} = {self._T} x {self._n_vars}")
        return Y.reshape(self._T, self._n_vars)

    def linear_initial_path(self) -> np.ndarray:
        """Linear interpolation from y_init to y_end, the default initial guess."""
        w = (np.arange(1, self._T + 1, dtype=float) / (self._T + 1.0))[:, None]
        return (1.0 - w) * self._y_init[None, :] + w * self._y_end[None, :]

    def terminal_value(self, last: Any, dtype=float) -> np.ndarray:
        """Evaluate the terminal lead state at the last interior state ``last``."""
        if self._terminal_policy is None:
            return self._y_end.astype(dtype)
        value = np.asarray(self._terminal_policy(np.asarray(last).copy()), dtype=dtype).ravel()
        if value.size != self._n_vars or not np.isfinite(value).all():
            raise ValueError("terminal_policy must return one finite value per variable")
        return value

    def terminal_derivative(self, last: Any) -> np.ndarray:
        """Evaluate ``d terminal_policy(last) / d last`` at ``last``."""
        last_arr = np.asarray(last, dtype=float).ravel()
        if self._terminal_policy is None:
            return np.zeros((self._n_vars, self._n_vars), dtype=float)
        if self._terminal_jacobian is not None:
            derivative = np.asarray(self._terminal_jacobian(last_arr.copy()), dtype=float)
        else:
            n = self._n_vars
            derivative = np.empty((n, n), dtype=float)
            for j in range(n):
                step = 1e-6 * max(1.0, abs(last_arr[j]))
                plus, minus = last_arr.copy(), last_arr.copy()
                plus[j] += step
                minus[j] -= step
                derivative[:, j] = (self.terminal_value(plus) - self.terminal_value(minus)) / (2.0 * step)
        if derivative.shape != (self._n_vars, self._n_vars) or not np.isfinite(derivative).all():
            raise ValueError("terminal_jacobian must be a finite square variable matrix")
        return derivative

    def invalidate_derivative_cache(self) -> None:
        """Invalidate cached derivative/JVP assumptions after an active-set change."""
        self.active_set_invalidations += 1
        if self._symbolic is not None and hasattr(self._symbolic, "invalidate_cache"):
            self._symbolic.invalidate_cache()

    # -- residual ---------------------------------------------------------
    def _date_args(self, Y: np.ndarray, t: int, y0: np.ndarray, yT: np.ndarray):
        yl = y0 if t == 0 else Y[t - 1]
        if t == self._T - 1:
            yp = self.terminal_value(Y[t], dtype=Y.dtype) if self._terminal_policy is not None else yT
        else:
            yp = Y[t + 1]
        return yp, Y[t], yl, self._exo[t]

    def _evaluate(self, yp, yc, yl, eps, t: int, dtype=float) -> np.ndarray:
        raw = self._equations(yp, yc, yl, eps)
        if np.dtype(dtype).kind == "c" and not np.iscomplexobj(raw):
            raise TypeError(
                "jvp_method='complex' requires a complex-safe equations_fn: the residual returned "
                "for complex inputs is real, so the function discards the imaginary part (np.real, "
                "float() or a float dtype) and the complex-step derivative would be identically zero; "
                "use jvp_method='central' or supply jvp_fn")
        out = np.asarray(raw, dtype=dtype).ravel()
        if out.size != self._n_vars:
            raise ValueError(
                f"equations_fn returned {out.size} equations at t={t + 1}, expected {self._n_vars}")
        return out

    def _stack(self, Y: np.ndarray, dtype=float, *, vp_last: np.ndarray | None = None,
               yp_last_base: np.ndarray | None = None) -> np.ndarray:
        y0 = self._y_init.astype(dtype)
        yT = self._y_end.astype(dtype)
        R = np.empty((self._T, self._n_vars), dtype=dtype)
        for t in range(self._T):
            if t == self._T - 1 and vp_last is not None and yp_last_base is not None:
                yl = y0 if t == 0 else Y[t - 1]
                yp = yp_last_base.astype(dtype) + vp_last
                yc = Y[t]
                eps = self._exo[t]
            else:
                yp, yc, yl, eps = self._date_args(Y, t, y0, yT)
            R[t] = self._evaluate(yp, yc, yl, eps, t, dtype)
        return R.ravel()

    def _ensure_evaluated(self, Y: np.ndarray) -> None:
        flat = Y.ravel()
        if self._cache_x is not None and self._cache_f is not None and np.array_equal(flat, self._cache_x):
            return
        R_raw = self._stack(Y, dtype=float).reshape(self._T, self._n_vars)
        if not np.isfinite(R_raw).all():
            raise StackedNewtonError("Nonfinite stacked residual")
        if self._mcp_specs:
            m = len(self._mcp_specs)
            R_mcp = np.empty_like(R_raw)
            cv_mat = np.empty((self._T, m), dtype=float)
            cf_mat = np.empty((self._T, m), dtype=float)
            active_rows: list[tuple[str, ...]] = []
            for t in range(self._T):
                R_mcp[t], cv_mat[t], cf_mat[t], tags_t = _mcp_date_transform(
                    Y[t], R_raw[t], self._mcp_specs, smoothing=self._mcp_smoothing
                )
                active_rows.append(tags_t)
            F = R_mcp.ravel()
            if not np.isfinite(F).all():
                raise StackedNewtonError("Nonfinite stacked residual")
            self._cache_mcp_cv = cv_mat
            self._cache_mcp_cf = cf_mat
            self._cache_active_set = tuple(active_rows)
        else:
            F = R_raw.ravel()
            self._cache_mcp_cv = None
            self._cache_mcp_cf = None
            self._cache_active_set = ()
        self._cache_x = flat.copy()
        self._cache_f_raw = R_raw.copy()
        self._cache_f = F.copy()

    def residual(self, Y_flat: Any) -> np.ndarray:
        """Stacked residual F(Y), shape ``(T * n_vars,)``.

        Raises :class:`StackedNewtonError` when the residual is not finite, so a
        line search can reject the trial point.
        """
        Y = self.reshape(np.asarray(Y_flat, dtype=float))
        self._ensure_evaluated(Y)
        assert self._cache_f is not None
        return self._cache_f.copy()

    def residual_matrix(self, Y_flat: Any) -> np.ndarray:
        """Stacked residual reshaped to ``(T, n_vars)``."""
        return self.residual(Y_flat).reshape(self._T, self._n_vars)

    def active_set(self, Y_flat: Any) -> tuple[tuple[str, ...], ...]:
        """Discrete MCP active-set signature across all dates at ``Y_flat``."""
        if not self._mcp_specs:
            return ()
        Y = self.reshape(np.asarray(Y_flat, dtype=float))
        self._ensure_evaluated(Y)
        return self._cache_active_set

    def audit_mcp_kkt(self, Y_flat: Any) -> dict[str, Any]:
        """Audit exact physical KKT complementarity conditions independently of Fischer-Burmeister.

        Evaluates the raw economic equations ``f(y_{t+1}, y_t, y_{t-1}, eps_t)`` directly
        (with ZERO smoothing) and checks:
        1. Unconstrained equation residuals ``|f_{t, i}|`` for all unconstrained rows ``i``.
        2. Primal bound feasibility (``y >= lb``, ``y <= ub``, ``y == pinned``).
        3. Dual multiplier sign feasibility (``s_sign * f >= 0`` at lower bound,
           ``-s_sign * f >= 0`` at upper bound).
        4. Exact complementarity slackness via both natural residual ``min(|y - b|, |f|)``
           and raw slackness product ``|(y - b) * f|``.
        """
        Y = self.reshape(np.asarray(Y_flat, dtype=float))
        R_raw = self._stack(Y, dtype=float).reshape(self._T, self._n_vars)
        if not np.isfinite(R_raw).all():
            raise StackedNewtonError("Nonfinite raw economic residual in KKT audit")
        constrained_rows = set(int(s[1]) for s in self._mcp_specs)
        unconstrained_rows = [i for i in range(self._n_vars) if i not in constrained_rows]
        unconstrained_res = (
            float(np.max(np.abs(R_raw[:, unconstrained_rows]), initial=0.0))
            if unconstrained_rows
            else 0.0
        )
        primal_violation = 0.0
        dual_violation = 0.0
        comp_natural = 0.0
        comp_product = 0.0
        min_strict_hypot = float("inf")
        binding_periods: dict[str, list[int]] = {}
        for v_idx, e_idx, s_sign, kind, lb_val, ub_val, k_name in self._mcp_specs:
            bound_dates: list[int] = []
            for t in range(self._T):
                val = float(Y[t, v_idx])
                fe = float(R_raw[t, e_idx])
                if kind == "PINNED":
                    assert lb_val is not None
                    err = abs(val - lb_val)
                    primal_violation = max(primal_violation, err)
                    comp_natural = max(comp_natural, err)
                    comp_product = max(comp_product, err)
                    bound_dates.append(t + 1)
                elif kind == "LOWER":
                    assert lb_val is not None
                    a = val - lb_val
                    b = s_sign * fe
                    primal_violation = max(primal_violation, max(0.0, -a))
                    dual_violation = max(dual_violation, max(0.0, -b))
                    comp_natural = max(comp_natural, min(abs(a), abs(b)))
                    comp_product = max(comp_product, abs(a * fe))
                    min_strict_hypot = min(min_strict_hypot, math.hypot(a, b))
                    if val <= lb_val + 1e-6:
                        bound_dates.append(t + 1)
                elif kind == "UPPER":
                    assert ub_val is not None
                    a = ub_val - val
                    b = -s_sign * fe
                    primal_violation = max(primal_violation, max(0.0, -a))
                    dual_violation = max(dual_violation, max(0.0, -b))
                    comp_natural = max(comp_natural, min(abs(a), abs(b)))
                    comp_product = max(comp_product, abs(a * fe))
                    min_strict_hypot = min(min_strict_hypot, math.hypot(a, b))
                    if val >= ub_val - 1e-6:
                        bound_dates.append(t + 1)
                elif kind == "TWO_SIDED":
                    assert lb_val is not None and ub_val is not None
                    a_l = val - lb_val
                    a_u = ub_val - val
                    primal_violation = max(primal_violation, max(0.0, -a_l, -a_u))
                    b_signed = s_sign * fe
                    # At interior: fe == 0; at lower: b_signed >= 0; at upper: b_signed <= 0
                    if a_l <= a_u:
                        dual_violation = max(dual_violation, max(0.0, -b_signed) if a_l <= 1e-6 else 0.0)
                        comp_natural = max(comp_natural, min(abs(a_l), abs(b_signed)))
                        min_strict_hypot = min(min_strict_hypot, math.hypot(a_l, max(0.0, b_signed)))
                    else:
                        dual_violation = max(dual_violation, max(0.0, b_signed) if a_u <= 1e-6 else 0.0)
                        comp_natural = max(comp_natural, min(abs(a_u), abs(b_signed)))
                        min_strict_hypot = min(min_strict_hypot, math.hypot(a_u, max(0.0, -b_signed)))
                    slack = min(abs(a_l), abs(a_u))
                    comp_product = max(comp_product, slack * abs(fe))
                    if val <= lb_val + 1e-6 or val >= ub_val - 1e-6:
                        bound_dates.append(t + 1)
            binding_periods[k_name] = bound_dates
        kkt_residual = max(unconstrained_res, primal_violation, dual_violation, comp_natural)
        return {
            "unconstrained_residual": unconstrained_res,
            "primal_bound_violation": primal_violation,
            "dual_sign_violation": dual_violation,
            "natural_complementarity_residual": comp_natural,
            "complementarity_product": comp_product,
            "kkt_residual": kkt_residual,
            "mcp_feasibility": max(primal_violation, dual_violation),
            "min_strict_complementarity": min_strict_hypot if self._mcp_specs else float("inf"),
            "binding_periods": binding_periods,
        }

    # -- Jacobian-vector product ------------------------------------------
    def jvp(self, Y_flat: Any) -> Callable[[np.ndarray], np.ndarray]:
        """Return ``matvec(v) = J(Y) v`` for the stacked Jacobian at ``Y``."""
        Y = np.array(self.reshape(np.asarray(Y_flat, dtype=float)), copy=True)
        flat = Y.ravel()
        self.operator_builds += 1
        cv_mat: np.ndarray | None = None
        cf_mat: np.ndarray | None = None
        if self._mcp_specs:
            self._ensure_evaluated(Y)
            assert self._cache_mcp_cv is not None and self._cache_mcp_cf is not None
            cv_mat = self._cache_mcp_cv.copy()
            cf_mat = self._cache_mcp_cf.copy()
        v_indices = self._mcp_v_indices
        e_indices = self._mcp_e_indices

        if self._factory is not None:
            inner = self._factory(flat.copy())
            if not callable(inner):
                raise TypeError("stacked_jvp_factory must return a callable")

            def matvec_factory(v):
                self.jvp_evaluations += 1
                v_arr = np.asarray(v, dtype=float).ravel()
                out = np.asarray(inner(v_arr), dtype=float).ravel()
                if out.size != self.n:
                    raise ValueError("stacked_jvp_factory product has the wrong size")
                if cv_mat is not None and cf_mat is not None:
                    V = self.reshape(v_arr)
                    out_2d = out.reshape(self._T, self._n_vars).copy()
                    out_2d[:, e_indices] = cf_mat * out_2d[:, e_indices] + cv_mat * V[:, v_indices]
                    return out_2d.ravel()
                return out
            return matvec_factory
        if self._jvp_fn is not None:
            raw_mv = self._analytic_matvec(Y)
        elif self._fd_rule == "complex":
            raw_mv = self._complex_matvec(Y)
        else:
            raw_mv = self._central_matvec(Y)

        def counted_matvec(v):
            self.jvp_evaluations += 1
            v_arr = np.asarray(v, dtype=float)
            out = raw_mv(v_arr)
            if cv_mat is not None and cf_mat is not None:
                V = self.reshape(v_arr)
                out_2d = out.reshape(self._T, self._n_vars).copy()
                out_2d[:, e_indices] = cf_mat * out_2d[:, e_indices] + cv_mat * V[:, v_indices]
                return out_2d.ravel()
            return out

        return counted_matvec

    def _analytic_matvec(self, Y: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
        T, n = self._T, self._n_vars
        zero = np.zeros(n)
        y0, yT = self._y_init, self._y_end
        D_term = self.terminal_derivative(Y[-1]) if self._terminal_policy is not None else None

        def matvec(v):
            V = self.reshape(np.asarray(v, dtype=float))
            out = np.empty((T, n))
            for t in range(T):
                yp, yc, yl, eps = self._date_args(Y, t, y0, yT)
                vl = zero if t == 0 else V[t - 1]
                if t == T - 1:
                    vp = (D_term @ V[t]) if D_term is not None else zero
                else:
                    vp = V[t + 1]
                row = np.asarray(self._jvp_fn(yp, yc, yl, eps, vp, V[t], vl), dtype=float).ravel()
                if row.size != n:
                    raise ValueError(f"jvp_fn returned {row.size} entries at t={t + 1}, expected {n}")
                out[t] = row
            return out.ravel()
        return matvec

    def _central_matvec(self, Y: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
        scale = max(1.0, _norm_inf(Y))
        D_term = self.terminal_derivative(Y[-1]) if self._terminal_policy is not None else None
        yp_last_base = self.terminal_value(Y[-1]) if self._terminal_policy is not None else None

        def matvec(v):
            V = self.reshape(np.asarray(v, dtype=float))
            vmax = _norm_inf(V)
            if vmax == 0.0:
                return np.zeros(self.n)
            h = self._fd_step * scale / vmax
            if D_term is not None and yp_last_base is not None:
                vp_last = D_term @ V[-1]
                plus = self._stack(Y + h * V, vp_last=h * vp_last, yp_last_base=yp_last_base)
                minus = self._stack(Y - h * V, vp_last=-h * vp_last, yp_last_base=yp_last_base)
            else:
                plus = self._stack(Y + h * V)
                minus = self._stack(Y - h * V)
            return (plus - minus) / (2.0 * h)
        return matvec

    def _complex_matvec(self, Y: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
        D_term = self.terminal_derivative(Y[-1]) if self._terminal_policy is not None else None
        yp_last_base = self.terminal_value(Y[-1]) if self._terminal_policy is not None else None

        def matvec(v):
            V = self.reshape(np.asarray(v, dtype=float))
            if not np.any(V):
                return np.zeros(self.n)
            Z = Y.astype(complex) + 1j * _COMPLEX_STEP * V
            try:
                if D_term is not None and yp_last_base is not None:
                    vp_last = 1j * _COMPLEX_STEP * (D_term @ V[-1])
                    out = self._stack(Z, dtype=complex, vp_last=vp_last, yp_last_base=yp_last_base)
                else:
                    out = self._stack(Z, dtype=complex)
            except TypeError as exc:
                raise self._complex_type_error(exc) from exc
            return out.imag / _COMPLEX_STEP
        return matvec

    @staticmethod
    def _complex_type_error(exc: TypeError) -> TypeError:
        """Normalise TypeErrors raised on complex inputs into one 'complex-safe' message."""
        if "complex-safe" in str(exc):
            return exc
        return TypeError("jvp_method='complex' requires a complex-safe equations_fn (equations_fn "
                         f"raised TypeError on complex inputs: {exc}); use jvp_method='central' or "
                         "supply jvp_fn")

    # -- per-date blocks --------------------------------------------------
    def blocks_at(self, yp: Any, yc: Any, yl: Any, eps: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Dense per-date blocks ``(A, B, C) = (df/dy_next, df/dy_curr, df/dy_prev)``.

        Uses ``blocks_fn`` when supplied; otherwise the columns of ``jvp_fn`` on
        unit directions when an analytic product is available; otherwise
        column-wise central differences with step ``fd_step * max(1, |y_j|)`` (the
        rule of :func:`solve_perfect_foresight`) or the complex step when
        ``jvp_method="complex"``.
        """
        n = self._n_vars
        yp = np.asarray(yp, dtype=float).ravel()
        yc = np.asarray(yc, dtype=float).ravel()
        yl = np.asarray(yl, dtype=float).ravel()
        if self._blocks_fn is None and self._jvp_fn is not None:
            zero = np.zeros(n)
            eye = np.eye(n)
            A = np.empty((n, n))
            B = np.empty((n, n))
            C = np.empty((n, n))
            for j in range(n):
                e = eye[j]
                A[:, j] = np.asarray(self._jvp_fn(yp, yc, yl, eps, e, zero, zero), dtype=float).ravel()
                B[:, j] = np.asarray(self._jvp_fn(yp, yc, yl, eps, zero, e, zero), dtype=float).ravel()
                C[:, j] = np.asarray(self._jvp_fn(yp, yc, yl, eps, zero, zero, e), dtype=float).ravel()
            return A, B, C
        if self._blocks_fn is not None:
            blocks = self._blocks_fn(yp, yc, yl, eps)
            if len(blocks) != 3:
                raise ValueError("blocks_fn must return (A, B, C)")
            out = []
            for name, block in zip("ABC", blocks):
                M = block.toarray().astype(float, copy=False) if sp.issparse(block) else np.asarray(block, dtype=float)
                if M.shape != (n, n):
                    raise ValueError(f"blocks_fn block {name} has shape {M.shape}, expected {(n, n)}")
                out.append(M)
            return out[0], out[1], out[2]
        if self._sparse_blocks_fn is not None or self._sparsity_pattern is not None:
            A_sp, B_sp, C_sp = self.sparse_blocks_at(yp, yc, yl, eps)
            return A_sp.toarray(), B_sp.toarray(), C_sp.toarray()
        args = [yp, yc, yl]
        result = []
        for which in range(3):
            M = np.empty((n, n))
            base = args[which]
            for j in range(n):
                if self._fd_rule == "complex":
                    cargs = [a.astype(complex) for a in args]
                    pert = cargs[which].copy()
                    pert[j] += 1j * _COMPLEX_STEP
                    cargs[which] = pert
                    try:
                        eval_out = self._evaluate(cargs[0], cargs[1], cargs[2], eps, 0, complex)
                    except TypeError as exc:
                        raise self._complex_type_error(exc) from exc
                    M[:, j] = eval_out.imag / _COMPLEX_STEP
                else:
                    h = self._fd_step * max(1.0, abs(base[j]))
                    up = [a for a in args]
                    dn = [a for a in args]
                    pu = base.copy()
                    pu[j] += h
                    pd_ = base.copy()
                    pd_[j] -= h
                    up[which] = pu
                    dn[which] = pd_
                    fp = self._evaluate(up[0], up[1], up[2], eps, 0)
                    fm = self._evaluate(dn[0], dn[1], dn[2], eps, 0)
                    M[:, j] = (fp - fm) / (2.0 * h)
            result.append(M)
        return result[0], result[1], result[2]

    def date_blocks(self, t: int, Y_flat: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Blocks ``(A_t, B_t, C_t)`` at date ``t`` (0-based) of the path ``Y``.

        All three derivatives are returned; the stacked Jacobian ignores ``A_{T-1}``
        and ``C_0`` because the boundary states are fixed. When ``terminal_policy``
        or ``mcp_specs`` is present, ``date_blocks`` includes the terminal chain
        rule at ``t = T - 1`` and the semismooth Clarke row derivatives.
        """
        Y = self.reshape(np.asarray(Y_flat, dtype=float))
        t_idx = int(t)
        if not 0 <= t_idx < self._T:
            raise ValueError(f"date index {t} outside 0..{self._T - 1}")
        yp, yc, yl, eps = self._date_args(Y, t_idx, self._y_init, self._y_end)
        A_t, B_t, C_t = (np.array(b, dtype=float, copy=True) for b in self.blocks_at(yp, yc, yl, eps))
        if t_idx == self._T - 1 and self._terminal_policy is not None:
            B_t = B_t + A_t @ self.terminal_derivative(yc)
        if self._mcp_specs:
            f_val = self._evaluate(yp, yc, yl, eps, t_idx, float)
            _, cv, cf, _ = _mcp_date_transform(
                yc, f_val, self._mcp_specs, smoothing=self._mcp_smoothing
            )
            for k, (v_idx, e_idx, _, _, _, _, _) in enumerate(self._mcp_specs):
                A_t[e_idx, :] *= cf[k]
                B_t[e_idx, :] *= cf[k]
                B_t[e_idx, v_idx] += cv[k]
                C_t[e_idx, :] *= cf[k]
        return A_t, B_t, C_t

    def sparse_blocks_at(self, yp: Any, yc: Any, yl: Any, eps: Any) -> tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]:
        """Sparse CSR per-date blocks ``(A, B, C)`` without allocating ``(T, n, n)`` arrays."""
        n = self._n_vars
        yp_a = np.asarray(yp, dtype=float).ravel()
        yc_a = np.asarray(yc, dtype=float).ravel()
        yl_a = np.asarray(yl, dtype=float).ravel()
        if self._sparse_blocks_fn is not None:
            blocks = self._sparse_blocks_fn(yp_a, yc_a, yl_a, eps)
            if len(blocks) != 3:
                raise ValueError("sparse_blocks_fn must return (A, B, C)")
            out_sp = []
            for name, block in zip("ABC", blocks):
                M = sp.csr_matrix(block, dtype=float)
                if M.shape != (n, n):
                    raise ValueError(f"sparse_blocks_fn block {name} has shape {M.shape}, expected {(n, n)}")
                M.eliminate_zeros()
                out_sp.append(M)
            return out_sp[0], out_sp[1], out_sp[2]
        if self._symbolic is not None and hasattr(self._symbolic, "sparse_blocks"):
            s_blocks = self._symbolic.sparse_blocks(yp_a, yc_a, yl_a, eps, role="preconditioner")
            out_sym = []
            for M in s_blocks:
                M_csr = sp.csr_matrix(M, dtype=float)
                M_csr.eliminate_zeros()
                out_sym.append(M_csr)
            return out_sym[0], out_sym[1], out_sym[2]
        if self._blocks_fn is not None:
            blocks = self._blocks_fn(yp_a, yc_a, yl_a, eps)
            if len(blocks) != 3:
                raise ValueError("blocks_fn must return (A, B, C)")
            out_b = []
            for name, block in zip("ABC", blocks):
                if sp.issparse(block):
                    M_csr = sp.csr_matrix(block, dtype=float)
                else:
                    arr = np.asarray(block, dtype=float)
                    if arr.shape != (n, n):
                        raise ValueError(f"blocks_fn block {name} has shape {arr.shape}, expected {(n, n)}")
                    M_csr = sp.csr_matrix(arr, dtype=float)
                if M_csr.shape != (n, n):
                    raise ValueError(f"blocks_fn block {name} has shape {M_csr.shape}, expected {(n, n)}")
                M_csr.eliminate_zeros()
                out_b.append(M_csr)
            return out_b[0], out_b[1], out_b[2]
        if self._sparsity_pattern is not None and self._pattern_coloring is not None:
            args = [yp_a, yc_a, yl_a]
            out_col = []
            for which in range(3):
                ii, jj = self._sparsity_pattern[which]
                if len(ii) == 0:
                    out_col.append(sp.csr_matrix((n, n), dtype=float))
                    continue
                g_cols, g_eidx, g_ecol = self._pattern_coloring[which]
                vals = np.empty(len(ii), dtype=float)
                base = args[which]
                for cols_g, eidx_g, ecol_g in zip(g_cols, g_eidx, g_ecol):
                    if self._fd_rule == "complex":
                        cargs = [a.astype(complex) for a in args]
                        pert = cargs[which].copy()
                        pert[cols_g] += 1j * _COMPLEX_STEP
                        cargs[which] = pert
                        try:
                            eval_out = self._evaluate(cargs[0], cargs[1], cargs[2], eps, 0, complex)
                        except TypeError as exc:
                            raise self._complex_type_error(exc) from exc
                        df = eval_out.imag / _COMPLEX_STEP
                        vals[eidx_g] = df[ii[eidx_g]]
                    else:
                        h_vec = self._fd_step * np.maximum(1.0, np.abs(base[cols_g]))
                        h_full = np.ones(n, dtype=float)
                        h_full[cols_g] = h_vec
                        pu = base.copy()
                        pd_ = base.copy()
                        pu[cols_g] += h_vec
                        pd_[cols_g] -= h_vec
                        up = list(args)
                        dn = list(args)
                        up[which] = pu
                        dn[which] = pd_
                        fp = self._evaluate(up[0], up[1], up[2], eps, 0)
                        fm = self._evaluate(dn[0], dn[1], dn[2], eps, 0)
                        df_raw = fp - fm
                        vals[eidx_g] = df_raw[ii[eidx_g]] / (2.0 * h_full[ecol_g])
                M_csr = sp.csr_matrix((vals, (ii, jj)), shape=(n, n), dtype=float)
                M_csr.eliminate_zeros()
                out_col.append(M_csr)
            return out_col[0], out_col[1], out_col[2]
        A_d, B_d, C_d = self.blocks_at(yp_a, yc_a, yl_a, eps)
        out_dense_sp = []
        for M_d in (A_d, B_d, C_d):
            M_csr = sp.csr_matrix(M_d, dtype=float)
            M_csr.eliminate_zeros()
            out_dense_sp.append(M_csr)
        return out_dense_sp[0], out_dense_sp[1], out_dense_sp[2]

    def sparse_date_blocks(self, t: int, Y_flat: Any) -> tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]:
        """Sparse CSR blocks ``(A_t, B_t, C_t)`` at date ``t`` including terminal & MCP chain rules."""
        Y = self.reshape(np.asarray(Y_flat, dtype=float))
        t_idx = int(t)
        if not 0 <= t_idx < self._T:
            raise ValueError(f"date index {t} outside 0..{self._T - 1}")
        yp, yc, yl, eps = self._date_args(Y, t_idx, self._y_init, self._y_end)
        A_t, B_t, C_t = (m.copy().tocsr() for m in self.sparse_blocks_at(yp, yc, yl, eps))
        if t_idx == self._T - 1 and self._terminal_policy is not None:
            D_term = sp.csr_matrix(self.terminal_derivative(yc), dtype=float)
            B_t = (B_t + A_t @ D_term).tocsr()
        if self._mcp_specs:
            f_val = self._evaluate(yp, yc, yl, eps, t_idx, float)
            _, cv, cf, _ = _mcp_date_transform(
                yc, f_val, self._mcp_specs, smoothing=self._mcp_smoothing
            )
            row_mult = np.ones(self._n_vars, dtype=float)
            for k, (_, e_idx, _, _, _, _, _) in enumerate(self._mcp_specs):
                row_mult[e_idx] = cf[k]
            D_row = sp.diags(row_mult, 0, shape=(self._n_vars, self._n_vars), format="csr")
            A_t = (D_row @ A_t).tocsr()
            B_t = (D_row @ B_t).tocsr()
            C_t = (D_row @ C_t).tocsr()
            if len(self._mcp_e_indices):
                B_add = sp.csr_matrix(
                    (cv, (self._mcp_e_indices, self._mcp_v_indices)),
                    shape=(self._n_vars, self._n_vars),
                    dtype=float,
                )
                B_t = (B_t + B_add).tocsr()
        A_t.eliminate_zeros()
        B_t.eliminate_zeros()
        C_t.eliminate_zeros()
        return A_t, B_t, C_t

    def steady_sparse_blocks(self) -> tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]:
        """Constant sparse CSR blocks at ``(y_end, y_end, y_end, steady_exogenous)`` (cached)."""
        if self._steady_sparse_blocks is None:
            A_sp, B_sp, C_sp = self.sparse_blocks_at(self._y_end, self._y_end, self._y_end, self._steady_eps)
            for M in (A_sp, B_sp, C_sp):
                if not np.isfinite(M.data).all():
                    raise ValueError("steady-state blocks are not finite; check y_end and steady_exogenous")
            self._steady_sparse_blocks = (A_sp, B_sp, C_sp)
        return self._steady_sparse_blocks

    def sparse_preconditioner_blocks(
        self,
        Y_flat: Any = None,
        *,
        active_set: tuple[tuple[str, ...], ...] | None = None,
        terminal_derivative: np.ndarray | None = None,
        use_active_rows: bool = True,
    ) -> tuple[Any, Any, Any]:
        """Sparse CSR blocks for steady/active-row preconditioning without dense ``(T, n, n)`` expansion."""
        A_ss, B_ss, C_ss = self.steady_sparse_blocks()
        if not self._mcp_specs and self._terminal_policy is None:
            return A_ss, B_ss, C_ss
        T, n = self._T, self._n_vars
        A_list: list[sp.csr_matrix] = [A_ss] * T
        B_list: list[sp.csr_matrix] = [B_ss] * T
        C_list: list[sp.csr_matrix] = [C_ss] * T
        if self._terminal_policy is not None:
            if terminal_derivative is None:
                y_last = self.reshape(Y_flat)[-1] if Y_flat is not None else self._y_end
                D_term = self.terminal_derivative(y_last)
            else:
                D_term = np.asarray(terminal_derivative, dtype=float)
            B_list[T - 1] = (B_list[T - 1] + A_list[T - 1] @ sp.csr_matrix(D_term, dtype=float)).tocsr()
        if self._mcp_specs:
            if self._mcp_smoothing > 0.0 and use_active_rows:
                Y_eval = self.reshape(Y_flat) if Y_flat is not None else self.linear_initial_path()
                self._ensure_evaluated(Y_eval)
                assert self._cache_mcp_cv is not None and self._cache_mcp_cf is not None
                cv_s = self._cache_mcp_cv
                cf_s = self._cache_mcp_cf
                for t in range(T):
                    row_mult = np.ones(n, dtype=float)
                    add_rows_s: list[int] = []
                    add_cols_s: list[int] = []
                    add_vals_s: list[float] = []
                    for k, (v_idx, e_idx, _, _, _, _, _) in enumerate(self._mcp_specs):
                        row_mult[e_idx] = float(cf_s[t, k])
                        add_rows_s.append(e_idx)
                        add_cols_s.append(v_idx)
                        add_vals_s.append(float(cv_s[t, k]))
                    D_row_s = sp.diags(row_mult, 0, shape=(n, n), format="csr")
                    At = (D_row_s @ A_list[t]).tocsr()
                    Bt = (D_row_s @ B_list[t]).tocsr()
                    Ct = (D_row_s @ C_list[t]).tocsr()
                    if add_rows_s:
                        Bt = (
                            Bt + sp.csr_matrix((add_vals_s, (add_rows_s, add_cols_s)), shape=(n, n), dtype=float)
                        ).tocsr()
                    At.eliminate_zeros()
                    Bt.eliminate_zeros()
                    Ct.eliminate_zeros()
                    A_list[t], B_list[t], C_list[t] = At, Bt, Ct
                return A_list, B_list, C_list
            if active_set is None:
                Y_ref = Y_flat if Y_flat is not None else self.linear_initial_path()
                active_set = self.active_set(Y_ref)
            cache_by_tags: dict[tuple[str, ...], tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]] = {}
            for t in range(T):
                tags_t = active_set[t] if t < len(active_set) else ()
                eff_tags = tuple(
                    tags_t[k] if (use_active_rows and k < len(tags_t)) else ("PINNED" if s[3] == "PINNED" else "FREE")
                    for k, s in enumerate(self._mcp_specs)
                )
                is_terminal = t == T - 1 and self._terminal_policy is not None
                if not is_terminal and eff_tags in cache_by_tags:
                    A_list[t], B_list[t], C_list[t] = cache_by_tags[eff_tags]
                    continue
                row_mult = np.ones(n, dtype=float)
                add_rows: list[int] = []
                add_cols: list[int] = []
                add_vals: list[float] = []
                for k, (v_idx, e_idx, s_sign, kind, _, _, _) in enumerate(self._mcp_specs):
                    tag = eff_tags[k]
                    if tag in ("PINNED", "ACTIVE_LOWER"):
                        row_mult[e_idx] = 0.0
                        add_rows.append(e_idx)
                        add_cols.append(v_idx)
                        add_vals.append(1.0)
                    elif tag == "ACTIVE_UPPER":
                        row_mult[e_idx] = 0.0
                        add_rows.append(e_idx)
                        add_cols.append(v_idx)
                        add_vals.append(-1.0)
                    else:
                        row_mult[e_idx] = -s_sign if kind == "UPPER" else s_sign
                D_row = sp.diags(row_mult, 0, shape=(n, n), format="csr")
                At = (D_row @ A_list[t]).tocsr()
                Bt = (D_row @ B_list[t]).tocsr()
                Ct = (D_row @ C_list[t]).tocsr()
                if add_rows:
                    Bt = (Bt + sp.csr_matrix((add_vals, (add_rows, add_cols)), shape=(n, n), dtype=float)).tocsr()
                At.eliminate_zeros()
                Bt.eliminate_zeros()
                Ct.eliminate_zeros()
                A_list[t], B_list[t], C_list[t] = At, Bt, Ct
                if not is_terminal:
                    cache_by_tags[eff_tags] = (At, Bt, Ct)
        return A_list, B_list, C_list

    def sparse_current_blocks(self, Y_flat: Any) -> tuple[list[sp.csr_matrix], list[sp.csr_matrix], list[sp.csr_matrix]]:
        """Per-date sparse CSR blocks along the trajectory without ``(T, n, n)`` dense storage."""
        Y = self.reshape(np.asarray(Y_flat, dtype=float))
        A_list: list[sp.csr_matrix] = []
        B_list: list[sp.csr_matrix] = []
        C_list: list[sp.csr_matrix] = []
        for t in range(self._T):
            At, Bt, Ct = self.sparse_date_blocks(t, Y)
            A_list.append(At)
            B_list.append(Bt)
            C_list.append(Ct)
        return A_list, B_list, C_list

    def steady_blocks(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Constant blocks at ``(y_end, y_end, y_end, steady_exogenous)`` (cached)."""
        if self._steady_blocks is None:
            A, B, C = self.blocks_at(self._y_end, self._y_end, self._y_end, self._steady_eps)
            if not (np.isfinite(A).all() and np.isfinite(B).all() and np.isfinite(C).all()):
                raise ValueError("steady-state blocks are not finite; check y_end and steady_exogenous")
            self._steady_blocks = (_readonly(A), _readonly(B), _readonly(C))
        return self._steady_blocks

    def preconditioner_blocks(
        self,
        Y_flat: Any = None,
        *,
        active_set: tuple[tuple[str, ...], ...] | None = None,
        terminal_derivative: np.ndarray | None = None,
        use_active_rows: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Blocks for steady/active-row preconditioning at ``Y_flat``."""
        A_ss, B_ss, C_ss = self.steady_blocks()
        if not self._mcp_specs and self._terminal_policy is None:
            return A_ss, B_ss, C_ss
        T, n = self._T, self._n_vars
        A = np.broadcast_to(A_ss, (T, n, n)).copy()
        B = np.broadcast_to(B_ss, (T, n, n)).copy()
        C = np.broadcast_to(C_ss, (T, n, n)).copy()
        if self._terminal_policy is not None:
            if terminal_derivative is None:
                y_last = self.reshape(Y_flat)[-1] if Y_flat is not None else self._y_end
                D_term = self.terminal_derivative(y_last)
            else:
                D_term = np.asarray(terminal_derivative, dtype=float)
            B[T - 1] = B[T - 1] + A[T - 1] @ D_term
        if self._mcp_specs:
            if self._mcp_smoothing > 0.0 and use_active_rows:
                Y_eval = self.reshape(Y_flat) if Y_flat is not None else self.linear_initial_path()
                self._ensure_evaluated(Y_eval)
                assert self._cache_mcp_cv is not None and self._cache_mcp_cf is not None
                cv_d = self._cache_mcp_cv
                cf_d = self._cache_mcp_cf
                for t in range(T):
                    for k, (v_idx, e_idx, _, _, _, _, _) in enumerate(self._mcp_specs):
                        cf_tk = float(cf_d[t, k])
                        A[t, e_idx, :] *= cf_tk
                        B[t, e_idx, :] *= cf_tk
                        C[t, e_idx, :] *= cf_tk
                        B[t, e_idx, v_idx] += float(cv_d[t, k])
                return A, B, C
            if active_set is None:
                Y_ref = Y_flat if Y_flat is not None else self.linear_initial_path()
                active_set = self.active_set(Y_ref)
            for t in range(T):
                tags_t = active_set[t] if t < len(active_set) else ()
                for k, (v_idx, e_idx, s_sign, kind, _, _, _) in enumerate(self._mcp_specs):
                    tag = tags_t[k] if (use_active_rows and k < len(tags_t)) else ("PINNED" if kind == "PINNED" else "FREE")
                    if tag in ("PINNED", "ACTIVE_LOWER"):
                        A[t, e_idx, :] = 0.0
                        C[t, e_idx, :] = 0.0
                        B[t, e_idx, :] = 0.0
                        B[t, e_idx, v_idx] = 1.0
                    elif tag == "ACTIVE_UPPER":
                        A[t, e_idx, :] = 0.0
                        C[t, e_idx, :] = 0.0
                        B[t, e_idx, :] = 0.0
                        B[t, e_idx, v_idx] = -1.0
                    else:
                        row_sign = -s_sign if kind == "UPPER" else s_sign
                        A[t, e_idx, :] *= row_sign
                        B[t, e_idx, :] *= row_sign
                        C[t, e_idx, :] *= row_sign
        return A, B, C

    def stacked_jacobian(self, Y_flat: Any) -> sp.csc_matrix:
        """Sparse block-tridiagonal Jacobian assembled from per-date blocks.

        Uses sparse per-date CSR blocks directly when ``block_format == 'sparse'``,
        ``n_vars >= 64``, or sparse block providers are attached, avoiding ``(T, n, n)``
        dense allocations at scale without evaluating ``steady_blocks`` unnecessarily.
        """
        T, n = self._T, self._n_vars
        Y = self.reshape(np.asarray(Y_flat, dtype=float))
        use_sparse_jac = (
            self._block_format == "sparse"
            or (
                self._block_format == "auto"
                and (
                    self._n_vars >= _AUTO_SPARSE_NVARS_THRESHOLD
                    or self._symbolic is not None
                    or self._sparse_blocks_fn is not None
                    or self._sparsity_pattern is not None
                )
            )
        )
        if use_sparse_jac:
            A_list, B_list, C_list = self.sparse_current_blocks(Y)
            return _assemble_sparse_from_csr(A_list, B_list, C_list, T, n, None)
        A = np.empty((T, n, n))
        B = np.empty((T, n, n))
        C = np.empty((T, n, n))
        for t in range(T):
            A[t], B[t], C[t] = self.date_blocks(t, Y)
        return _assemble_sparse(A, B, C, T, n, None)

    def current_blocks(self, Y_flat: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per-date blocks along the whole path as ``(T, n, n)`` arrays."""
        T, n = self._T, self._n_vars
        Y = self.reshape(np.asarray(Y_flat, dtype=float))
        A = np.empty((T, n, n))
        B = np.empty((T, n, n))
        C = np.empty((T, n, n))
        for t in range(T):
            A[t], B[t], C[t] = self.date_blocks(t, Y)
        return A, B, C


# ---------------------------------------------------------------------------
# Block-tridiagonal-in-time preconditioners
# ---------------------------------------------------------------------------
def _expand_blocks(A: Any, B: Any, C: Any, T: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Return read-only copies of ``(A, B, C)`` as ``(T, n, n)`` arrays and whether they are constant.

    Copies decouple the operator from the caller's arrays: mutating the inputs after
    construction changes neither :meth:`BlockTridiagonalPreconditioner.apply` nor
    :meth:`BlockTridiagonalPreconditioner.to_sparse`.
    """
    B = np.asarray(B, dtype=float)
    if B.ndim == 2:
        n = B.shape[0]
        if B.shape != (n, n):
            raise ValueError(f"B must be square, got shape {B.shape}")
        A = np.asarray(A, dtype=float)
        C = np.asarray(C, dtype=float)
        if A.shape != (n, n) or C.shape != (n, n):
            raise ValueError("A, B and C must share the same (n, n) shape")
        if not (np.isfinite(A).all() and np.isfinite(B).all() and np.isfinite(C).all()):
            raise ValueError("preconditioner blocks must be finite")
        A, B, C = _readonly(A), _readonly(B), _readonly(C)
        return (np.broadcast_to(A, (T, n, n)), np.broadcast_to(B, (T, n, n)),
                np.broadcast_to(C, (T, n, n)), True)
    if B.ndim == 3:
        if B.shape[0] != T or B.shape[1] != B.shape[2]:
            raise ValueError(f"per-date B must have shape (T, n, n) with T={T}, got {B.shape}")
        A = np.asarray(A, dtype=float)
        C = np.asarray(C, dtype=float)
        if A.shape != B.shape or C.shape != B.shape:
            raise ValueError("per-date A, B and C must share the same (T, n, n) shape")
        if not (np.isfinite(A).all() and np.isfinite(B).all() and np.isfinite(C).all()):
            raise ValueError("preconditioner blocks must be finite")
        return _readonly(A), _readonly(B), _readonly(C), False
    raise ValueError("blocks must be (n, n) constant matrices or (T, n, n) per-date arrays")


def _is_sparse_blocks(B: Any) -> bool:
    if sp.issparse(B):
        return True
    if isinstance(B, (list, tuple)) and len(B) > 0 and sp.issparse(B[0]):
        return True
    return False


def _normalize_sparse_blocks(
    A: Any, B: Any, C: Any, T: int
) -> tuple[tuple[sp.csr_matrix, ...], tuple[sp.csr_matrix, ...], tuple[sp.csr_matrix, ...], int, bool]:
    """Normalize constant or per-date sparse blocks into read-only CSR tuples."""
    if sp.issparse(B):
        B_csr = sp.csr_matrix(B, dtype=float)
        n = int(B_csr.shape[0])
        if B_csr.shape != (n, n):
            raise ValueError(f"B must be square, got shape {B_csr.shape}")
        A_csr = sp.csr_matrix(A, dtype=float)
        C_csr = sp.csr_matrix(C, dtype=float)
        if A_csr.shape != (n, n) or C_csr.shape != (n, n):
            raise ValueError("A, B and C must share the same (n, n) shape")
        for M in (A_csr, B_csr, C_csr):
            if not np.isfinite(M.data).all():
                raise ValueError("preconditioner blocks must be finite")
            M.eliminate_zeros()
        return (A_csr,), (B_csr,), (C_csr,), n, True
    if isinstance(B, (list, tuple)) and len(B) == T and isinstance(A, (list, tuple)) and isinstance(C, (list, tuple)):
        if len(A) != T or len(C) != T:
            raise ValueError(f"per-date sparse A, B, C must each have length T={T}")
        B_first = sp.csr_matrix(B[0], dtype=float)
        n = int(B_first.shape[0])
        if B_first.shape != (n, n):
            raise ValueError(f"per-date sparse B[0] must be square, got {B_first.shape}")
        A_out: list[sp.csr_matrix] = []
        B_out: list[sp.csr_matrix] = []
        C_out: list[sp.csr_matrix] = []
        memo: dict[int, sp.csr_matrix] = {}
        for seq, dst in ((A, A_out), (B, B_out), (C, C_out)):
            for mat in seq:
                mid = id(mat)
                if mid in memo:
                    dst.append(memo[mid])
                    continue
                M_csr = sp.csr_matrix(mat, dtype=float)
                if M_csr.shape != (n, n):
                    raise ValueError(f"per-date sparse block has shape {M_csr.shape}, expected {(n, n)}")
                if not np.isfinite(M_csr.data).all():
                    raise ValueError("preconditioner blocks must be finite")
                M_csr.eliminate_zeros()
                memo[mid] = M_csr
                dst.append(M_csr)
        return tuple(A_out), tuple(B_out), tuple(C_out), n, False
    raise ValueError("sparse blocks must be (n, n) sparse matrices or length-T sequences of (n, n) sparse matrices")


def _assemble_sparse_from_csr(
    A_seq: Sequence[sp.csr_matrix],
    B_seq: Sequence[sp.csr_matrix],
    C_seq: Sequence[sp.csr_matrix],
    T: int,
    n: int,
    time_block: int | None,
    *,
    constant: bool = False,
) -> sp.csc_matrix:
    """Assemble stacked CSC matrix directly from CSR blocks without dense ``(n, n)`` expansion."""
    N = T * n
    idx_dtype = np.int32 if N < (1 << 31) else np.int64
    if constant and len(B_seq) == 1:
        A0 = A_seq[0].tocoo()
        B0 = B_seq[0].tocoo()
        C0 = C_seq[0].tocoo()
        t_b = np.arange(T, dtype=idx_dtype)[:, None]
        row_parts = [(t_b * n + B0.row.astype(idx_dtype)[None, :]).ravel()]
        col_parts = [(t_b * n + B0.col.astype(idx_dtype)[None, :]).ravel()]
        val_parts = [np.tile(B0.data, T)]
        if T > 1:
            if time_block is None:
                valid_t = np.arange(T - 1, dtype=idx_dtype)
            else:
                all_t = np.arange(T - 1, dtype=idx_dtype)
                valid_t = all_t[(all_t // time_block) == ((all_t + 1) // time_block)]
            if len(valid_t) > 0:
                t_a = valid_t[:, None]
                if A0.nnz:
                    row_parts.append((t_a * n + A0.row.astype(idx_dtype)[None, :]).ravel())
                    col_parts.append(((t_a + 1) * n + A0.col.astype(idx_dtype)[None, :]).ravel())
                    val_parts.append(np.tile(A0.data, len(valid_t)))
                if C0.nnz:
                    row_parts.append(((t_a + 1) * n + C0.row.astype(idx_dtype)[None, :]).ravel())
                    col_parts.append((t_a * n + C0.col.astype(idx_dtype)[None, :]).ravel())
                    val_parts.append(np.tile(C0.data, len(valid_t)))
        rows = np.concatenate(row_parts)
        cols = np.concatenate(col_parts)
        vals = np.concatenate(val_parts)
        mat = sp.csc_matrix((vals, (rows, cols)), shape=(N, N), dtype=float)
        mat.eliminate_zeros()
        return mat

    coo_memo: dict[int, sp.coo_matrix] = {}

    def _as_coo(m: sp.csr_matrix) -> sp.coo_matrix:
        mid = id(m)
        cached = coo_memo.get(mid)
        if cached is None:
            cached = m.tocoo()
            coo_memo[mid] = cached
        return cached

    row_parts_v: list[np.ndarray] = []
    col_parts_v: list[np.ndarray] = []
    val_parts_v: list[np.ndarray] = []
    for t in range(T):
        Bt = _as_coo(B_seq[0] if constant else B_seq[t])
        if Bt.nnz:
            row_parts_v.append(idx_dtype(t * n) + Bt.row.astype(idx_dtype))
            col_parts_v.append(idx_dtype(t * n) + Bt.col.astype(idx_dtype))
            val_parts_v.append(Bt.data)
        same_next = t + 1 < T and (time_block is None or (t // time_block) == ((t + 1) // time_block))
        if same_next:
            At = _as_coo(A_seq[0] if constant else A_seq[t])
            if At.nnz:
                row_parts_v.append(idx_dtype(t * n) + At.row.astype(idx_dtype))
                col_parts_v.append(idx_dtype((t + 1) * n) + At.col.astype(idx_dtype))
                val_parts_v.append(At.data)
            Ct1 = _as_coo(C_seq[0] if constant else C_seq[t + 1])
            if Ct1.nnz:
                row_parts_v.append(idx_dtype((t + 1) * n) + Ct1.row.astype(idx_dtype))
                col_parts_v.append(idx_dtype(t * n) + Ct1.col.astype(idx_dtype))
                val_parts_v.append(Ct1.data)
    if not val_parts_v:
        return sp.csc_matrix((N, N), dtype=float)
    mat = sp.csc_matrix(
        (np.concatenate(val_parts_v), (np.concatenate(row_parts_v), np.concatenate(col_parts_v))),
        shape=(N, N),
        dtype=float,
    )
    mat.eliminate_zeros()
    return mat


def _assemble_sparse(A: np.ndarray, B: np.ndarray, C: np.ndarray, T: int, n: int,
                     time_block: int | None) -> sp.csc_matrix:
    """kron-style assembly of the stacked matrix, masking links across time blocks."""
    rows = []
    cols = []
    vals = []
    ii_mesh, jj_mesh = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    ii = ii_mesh.ravel()
    jj = jj_mesh.ravel()
    for t in range(T):
        rows.append(t * n + ii)
        cols.append(t * n + jj)
        vals.append(B[t].ravel())
        same_next = t + 1 < T and (time_block is None or (t // time_block) == ((t + 1) // time_block))
        if same_next:
            rows.append(t * n + ii)
            cols.append((t + 1) * n + jj)
            vals.append(A[t].ravel())
            rows.append((t + 1) * n + ii)
            cols.append(t * n + jj)
            vals.append(C[t + 1].ravel())
    mat = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                        shape=(T * n, T * n))
    mat.eliminate_zeros()
    return mat


class _ThomasFactor:
    """Block-LU factors of one block-tridiagonal stretch of ``L`` dates."""

    def __init__(self, A: np.ndarray, B: np.ndarray, C: np.ndarray):
        L = B.shape[0]
        self.length = L
        self.C = C
        self.lu = []
        self.U = []
        D = np.array(B[0], copy=True)
        self.lu.append(self._factor(D, 0))
        for t in range(1, L):
            U_prev = scipy.linalg.lu_solve(self.lu[t - 1], A[t - 1], check_finite=False)
            self.U.append(U_prev)
            D = B[t] - C[t] @ U_prev
            self.lu.append(self._factor(D, t))

    @staticmethod
    def _factor(D: np.ndarray, t: int):
        """LU of the pivot ``D``; reject it when singular or numerically singular.

        A pivot of a rank-deficient block is rarely exactly zero in floating point
        (rounding leaves entries of order 1e-17), so the test is LAPACK's reciprocal
        1-norm condition estimate ``rcond < n * eps`` in addition to an exact zero.
        SciPy's exact-zero ``LinAlgWarning`` is converted into this exception.
        """
        n = D.shape[0]
        anorm = float(np.linalg.norm(D, 1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", scipy.linalg.LinAlgWarning)
            lu, piv = scipy.linalg.lu_factor(D, check_finite=False)
        rcond = 0.0
        if np.isfinite(lu).all() and not np.any(np.diag(lu) == 0.0) and anorm > 0.0:
            gecon, = scipy.linalg.lapack.get_lapack_funcs(("gecon",), (lu,))
            rcond, info = gecon(lu, anorm, norm="1")
            rcond = float(rcond) if info == 0 and np.isfinite(rcond) else 0.0
        if rcond < n * np.finfo(float).eps:
            raise _SingularPivotError(
                f"block-Thomas pivot D_{t + 1} is singular (reciprocal condition estimate {rcond:.2e} "
                f"below n * eps = {n * np.finfo(float).eps:.2e}); the block-Thomas elimination needs every "
                "leading pivot nonsingular, which a nonsingular stacked matrix does not guarantee; "
                "use method='splu'")
        return lu, piv

    @property
    def memory_bytes(self) -> int:
        total = sum(lu.nbytes + piv.nbytes for lu, piv in self.lu)
        total += sum(U.nbytes for U in self.U)
        return int(total)

    def solve(self, R: np.ndarray) -> np.ndarray:
        """Solve for right-hand sides ``R`` of shape ``(L, n)`` or ``(L, n, batch)``."""
        L = self.length
        z = np.empty_like(R, dtype=float)
        z[0] = scipy.linalg.lu_solve(self.lu[0], R[0], check_finite=False)
        for t in range(1, L):
            rhs = R[t] - np.tensordot(self.C[t], z[t - 1], axes=([1], [0]))
            z[t] = scipy.linalg.lu_solve(self.lu[t], rhs, check_finite=False)
        for t in range(L - 2, -1, -1):
            z[t] -= np.tensordot(self.U[t], z[t + 1], axes=([1], [0]))
        return z


class BlockTridiagonalPreconditioner:
    """Exact inverse of a block-tridiagonal-in-time stacked matrix.

    ``J0 = kron(I_T, B) + kron(S, A) + kron(S', C)`` for constant blocks (``S`` the
    upper shift), or the matrix with per-date blocks when ``A, B, C`` have shape
    ``(T, n, n)``. ``method="thomas"`` stores the block-Thomas factors (T dense
    LU factors of size n plus T-1 coupling matrices, O(T n^2) memory);
    ``method="splu"`` uses SuperLU on the sparse assembly. ``time_block=H`` drops
    the links between consecutive H-date blocks (block Jacobi in time): every
    full block reuses one factorization and a shorter remainder block gets its
    own. With ``H = T`` (the
    default) the operator is the exact inverse of ``J0``. The blocks are copied
    (read-only), so later changes to the caller's arrays do not reach the operator.

    ``method="thomas"`` raises ``ValueError`` when a leading pivot ``D_t`` is
    singular or numerically singular (LAPACK reciprocal condition estimate below
    ``n * eps``) even if the stacked matrix is not, and when the finished
    factorization fails a one-vector accuracy check: for a fixed random ``r`` the
    normwise backward error ``|J0 x - r|_inf / (|J0|_inf |x|_inf + |r|_inf)`` of
    ``x = apply(r)`` must not exceed 1e-10 (a backward-stable solve gives about
    1e-16 whatever the conditioning of ``J0``). ``method="splu"`` handles these
    cases; the named preconditioners of :func:`solve_stacked_newton_krylov` fall
    back to it automatically. ``method="splu"`` raises ``ValueError`` only when
    SuperLU cannot factor the stacked matrix.

    Parameters
    ----------
    A, B, C : array_like
        ``df/dy_next``, ``df/dy_curr``, ``df/dy_prev``: constant ``(n, n)`` blocks
        (typically :meth:`StackedProblem.steady_blocks`) or ``(T, n, n)`` per-date arrays.
    n_periods : int
        Horizon T.
    method : {"thomas", "splu"}
    time_block : int, optional
        Block length H in dates, ``1 <= H <= T``.
    """

    def __init__(self, A: Any, B: Any, C: Any, n_periods: int, *, method: str = "thomas",
                 time_block: int | None = None,
                 ilu_drop_tol: float = 1e-4, ilu_fill_factor: float = 10.0):
        T = _check_positive_int(n_periods, "n_periods")
        if method not in ("thomas", "splu", "spilu"):
            raise ValueError(f"unknown method {method!r}; expected 'thomas', 'splu' or 'spilu'")
        ilu_dt = _check_positive_float(ilu_drop_tol, "ilu_drop_tol")
        ilu_ff = _check_positive_float(ilu_fill_factor, "ilu_fill_factor")
        if ilu_ff < 1.0:
            raise ValueError(f"ilu_fill_factor must be >= 1.0, got {ilu_ff!r}")
        self._sparse_input = _is_sparse_blocks(B)
        self._A_sp: tuple[sp.csr_matrix, ...] | None = None
        self._B_sp: tuple[sp.csr_matrix, ...] | None = None
        self._C_sp: tuple[sp.csr_matrix, ...] | None = None
        if self._sparse_input:
            if method == "thomas":
                raise ValueError("method='thomas' requires dense blocks; use method='splu' or 'spilu' for sparse blocks")
            A_sp, B_sp, C_sp, n, constant = _normalize_sparse_blocks(A, B, C, T)
            self._A_sp, self._B_sp, self._C_sp = A_sp, B_sp, C_sp
            A3 = B3 = C3 = np.empty((0, 0, 0), dtype=float)
        else:
            A3, B3, C3, constant = _expand_blocks(A, B, C, T)
            n = int(B3.shape[1])
        if time_block is not None:
            H = _check_positive_int(time_block, "time_block")
            if H > T:
                raise ValueError(f"time_block ({H}) cannot exceed n_periods ({T})")
        else:
            H = T
        self._T, self._n, self._H = T, n, H
        self._method = method
        self._constant = constant
        self._A, self._B, self._C = A3, B3, C3
        self._ilu_drop_tol = ilu_dt
        self._ilu_fill_factor = ilu_ff
        self.shape = (T * n, T * n)
        self._factors: list[tuple[int, int, Any]] = []   # (start, length, factor)
        self._main_batched: tuple[Any, int] | None = None
        self._splu: Any = None
        self._lu_bytes = 0
        if method == "thomas":
            self._build_thomas()
        elif method == "splu":
            mat_csc = self.to_sparse()
            try:
                self._splu = spla.splu(mat_csc)
            except RuntimeError as exc:
                raise ValueError(f"SuperLU factorization of the stacked matrix is singular: {exc}") from exc
            del mat_csc
            self._lu_bytes = int((self._splu.L.nnz + self._splu.U.nnz) * 12)
            probe = self._splu.solve(np.ones(T * n))
            if not np.isfinite(probe).all():
                raise ValueError("SuperLU factorization of the stacked matrix is singular (nonfinite solve)")
        else:
            mat_csc = self.to_sparse()
            try:
                self._splu = spla.spilu(
                    mat_csc, drop_tol=self._ilu_drop_tol, fill_factor=self._ilu_fill_factor
                )
            except RuntimeError as exc:
                raise ValueError(f"Sparse ILU factorization of the stacked matrix failed: {exc}") from exc
            del mat_csc
            self._lu_bytes = int((self._splu.L.nnz + self._splu.U.nnz) * 12)
            probe = self._splu.solve(np.ones(T * n))
            if not np.isfinite(probe).all():
                raise ValueError("Sparse ILU factorization produced a nonfinite solve")

    def _build_thomas(self) -> None:
        T, H = self._T, self._H
        count, rem = divmod(T, H)
        if self._constant:
            main = _ThomasFactor(self._A[:H], self._B[:H], self._C[:H])
            self._main_batched = (main, count)
            self._factors = [(k * H, H, main) for k in range(count)]
            if rem:
                tail = _ThomasFactor(self._A[:rem], self._B[:rem], self._C[:rem])
                self._factors.append((count * H, rem, tail))
        else:
            self._main_batched = None
            factor_cache: dict[tuple[int, bytes, bytes, bytes], _ThomasFactor] = {}
            start = 0
            while start < T:
                length = min(H, T - start)
                A_sub = self._A[start:start + length]
                B_sub = self._B[start:start + length]
                C_sub = self._C[start:start + length]
                key = (
                    length,
                    np.ascontiguousarray(A_sub).tobytes(),
                    np.ascontiguousarray(B_sub).tobytes(),
                    np.ascontiguousarray(C_sub).tobytes(),
                )
                block = factor_cache.get(key)
                if block is None:
                    block = _ThomasFactor(A_sub, B_sub, C_sub)
                    factor_cache[key] = block
                self._factors.append((start, length, block))
                start += length
        seen = set()
        total = 0
        for _, _, factor in self._factors:
            if id(factor) not in seen:
                seen.add(id(factor))
                total += factor.memory_bytes
        self._lu_bytes = int(total)
        self._check_thomas_accuracy()

    def _check_thomas_accuracy(self) -> None:
        """Reject a factorization whose normwise backward error on one fixed vector exceeds 1e-10.

        The pivot test catches rounding-level pivots; this catches the remaining
        ill-conditioned pivots that make the unpivoted block elimination inaccurate
        although every factor is finite. Cost: one application and one block product.
        """
        T, n = self._T, self._n
        r = np.random.default_rng(0).standard_normal((T, n))
        with np.errstate(all="ignore"):
            x = self._thomas_solve(r)
            residual = self._stacked_matvec(x) - r
        if self._constant:
            rows = np.abs(self._A[0]).sum(axis=1) + np.abs(self._B[0]).sum(axis=1) + np.abs(self._C[0]).sum(axis=1)
        else:
            rows = np.abs(self._A).sum(axis=2) + np.abs(self._B).sum(axis=2) + np.abs(self._C).sum(axis=2)
        denom = float(np.max(rows)) * _norm_inf(x) + _norm_inf(r)
        backward = _norm_inf(residual) / denom if np.isfinite(x).all() and np.isfinite(denom) else float("inf")
        if not np.isfinite(backward) or backward > _THOMAS_BACKWARD_TOL:
            raise _SingularPivotError(
                f"block-Thomas pivots are too ill-conditioned: normwise backward error {backward:.2e} on a "
                f"random right-hand side exceeds {_THOMAS_BACKWARD_TOL:.0e}; the unpivoted block "
                "elimination is inaccurate for this matrix; use method='splu'")

    def _stacked_matvec(self, X: np.ndarray) -> np.ndarray:
        """``J0 X`` for a ``(T, n)`` array, with the links across time blocks dropped."""
        T, H = self._T, self._H
        if self._constant:
            A0, B0, C0 = self._A[0], self._B[0], self._C[0]
            out = X @ B0.T
            upper = X[1:] @ A0.T
            lower = X[:-1] @ C0.T
        else:
            out = np.einsum("tij,tj->ti", self._B, X)
            upper = np.einsum("tij,tj->ti", self._A[:-1], X[1:])
            lower = np.einsum("tij,tj->ti", self._C[1:], X[:-1])
        if T > 1:
            link = ((np.arange(T - 1) // H) == (np.arange(1, T) // H))[:, None]
            out[:-1] += np.where(link, upper, 0.0)
            out[1:] += np.where(link, lower, 0.0)
        return out

    # -- properties -------------------------------------------------------
    @property
    def n_periods(self) -> int:
        """Horizon T."""
        return self._T

    @property
    def n_vars(self) -> int:
        """Variables per date (block size n)."""
        return self._n

    @property
    def time_block(self) -> int:
        """Block length in dates (``n_periods`` for the exact inverse)."""
        return self._H

    @property
    def method(self) -> str:
        """Factorization method, ``"thomas"`` or ``"splu"``."""
        return self._method

    @property
    def memory_bytes(self) -> int:
        """Bytes held by the factorization (LU factors and coupling matrices)."""
        return self._lu_bytes

    @property
    def name(self) -> str:
        """Label recorded by the solver, e.g. ``block_tridiagonal[thomas, exact]``."""
        kind = "exact" if self._H == self._T else f"time_block={self._H}"
        return f"block_tridiagonal[{self._method}, {kind}]"

    def to_sparse(self) -> sp.csc_matrix:
        """The (block-masked) stacked matrix this operator inverts."""
        tb = None if self._H == self._T else self._H
        if self._sparse_input:
            assert self._A_sp is not None and self._B_sp is not None and self._C_sp is not None
            return _assemble_sparse_from_csr(
                self._A_sp, self._B_sp, self._C_sp, self._T, self._n, tb, constant=self._constant
            )
        return _assemble_sparse(self._A, self._B, self._C, self._T, self._n, tb)

    # -- application ------------------------------------------------------
    def _thomas_solve(self, R: np.ndarray) -> np.ndarray:
        """Block-Thomas solve for a ``(T, n)`` right-hand side (no finiteness check)."""
        out = np.empty_like(R, dtype=float)
        if self._main_batched is not None:
            main, count = self._main_batched
            H = self._H
            if count:
                block = R[:count * H].reshape(count, H, self._n).transpose(1, 2, 0)
                out[:count * H] = main.solve(block).transpose(2, 0, 1).reshape(count * H, self._n)
            if count * H < self._T:
                start, length, tail = self._factors[-1]
                out[start:] = tail.solve(R[start:])
        else:
            for start, length, factor in self._factors:
                out[start:start + length] = factor.solve(R[start:start + length])
        return out

    def apply(self, r: Any) -> np.ndarray:
        """Solve ``J0 x = r`` for a flat or ``(T, n)`` right-hand side; returns flat ``x``."""
        R = np.asarray(r, dtype=float)
        if R.size != self.shape[0]:
            raise ValueError(f"right-hand side has {R.size} entries, expected {self.shape[0]}")
        if self._method in ("splu", "spilu"):
            assert self._splu is not None
            out = self._splu.solve(R.ravel())
        else:
            out = self._thomas_solve(R.reshape(self._T, self._n)).ravel()
        if not np.isfinite(out).all():
            raise StackedNewtonError("Nonfinite block-tridiagonal preconditioner action")
        return out

    def as_linear_operator(self) -> spla.LinearOperator:
        """SciPy ``LinearOperator`` wrapping :meth:`apply`."""
        op = spla.LinearOperator(self.shape, matvec=self.apply, dtype=float)
        op.memory_bytes = self.memory_bytes  # type: ignore[attr-defined]
        return op


class StructuredBlockTridiagonalPreconditioner:
    """Protocol for model-specific approximate inverses of a stacked Jacobian.

    Two ways to use it:

    1. Supply per-date callables and a sweep. ``diag_solve(t, r_t)`` returns
       ``D_t^{-1} r_t``, ``lower_apply(t, x)`` returns ``C_t x`` (the action of the
       block below the diagonal on the previous date) and ``upper_apply(t, x)``
       returns ``A_t x`` (the block above, acting on the next date). The sweeps are
       ``"jacobi"`` (``x_t = D_t^{-1} r_t``), ``"forward"`` (block Gauss-Seidel,
       ``x = (D + L)^{-1} r``), ``"backward"`` (``x = (D + U)^{-1} r``) and
       ``"symmetric"`` (``x = (D + U)^{-1} D (D + L)^{-1} r``, the classical block SGS
       formula).
    2. Subclass and override :meth:`apply` with a global structured elimination, so
       that a model-specific transition solver can supply its own elimination. In
       this release no puremacro module uses the protocol.

    Either way, :meth:`as_linear_operator` returns the object SciPy's Krylov
    solvers accept, and :meth:`apply` raises :class:`StackedNewtonError` on a
    nonfinite action (inside :func:`solve_stacked_newton_krylov` that error ends
    the solve with the last state attached).
    """

    def __init__(self, n_periods: int, n_vars: int, *, diag_solve: Callable | None = None,
                 lower_apply: Callable | None = None, upper_apply: Callable | None = None,
                 sweep: str = "symmetric", name: str | None = None):
        T = _check_positive_int(n_periods, "n_periods")
        n = _check_positive_int(n_vars, "n_vars")
        if sweep not in ("jacobi", "forward", "backward", "symmetric"):
            raise ValueError(f"unknown sweep {sweep!r}; expected jacobi, forward, backward or symmetric")
        overridden = type(self).apply is not StructuredBlockTridiagonalPreconditioner.apply
        if not overridden:
            if diag_solve is None or not callable(diag_solve):
                raise ValueError("supply a callable diag_solve or override apply() in a subclass")
            if sweep in ("forward", "symmetric") and not callable(lower_apply):
                raise ValueError(f"sweep={sweep!r} requires a callable lower_apply")
            if sweep in ("backward", "symmetric") and not callable(upper_apply):
                raise ValueError(f"sweep={sweep!r} requires a callable upper_apply")
        self._T, self._n = T, n
        self.shape = (T * n, T * n)
        self._diag_solve = diag_solve
        self._lower = lower_apply
        self._upper = upper_apply
        self._sweep = sweep
        self._name = name

    @property
    def n_periods(self) -> int:
        """Horizon T."""
        return self._T

    @property
    def n_vars(self) -> int:
        """Variables per date."""
        return self._n

    @property
    def sweep(self) -> str:
        """Sweep of the per-date form: jacobi, forward, backward or symmetric."""
        return self._sweep

    @property
    def name(self) -> str:
        """Label recorded by the solver (the ``name`` argument or ``structured[<sweep>]``)."""
        return self._name or f"structured[{self._sweep}]"

    def _reshape(self, r: Any) -> np.ndarray:
        R = np.asarray(r, dtype=float)
        if R.size != self.shape[0]:
            raise ValueError(f"right-hand side has {R.size} entries, expected {self.shape[0]}")
        return R.reshape(self._T, self._n)

    def _solve(self, t: int, rhs: np.ndarray) -> np.ndarray:
        if self._diag_solve is None:
            raise ValueError("diag_solve is None")
        out = np.asarray(self._diag_solve(t, rhs), dtype=float).ravel()
        if out.size != self._n:
            raise ValueError(f"diag_solve returned {out.size} entries at date {t}, expected {self._n}")
        return out

    def _act(self, fn: Callable | None, t: int, x: np.ndarray) -> np.ndarray:
        if fn is None:
            raise ValueError("off-diagonal callable is None")
        out = np.asarray(fn(t, x), dtype=float).ravel()
        if out.size != self._n:
            raise ValueError(f"off-diagonal action returned {out.size} entries at date {t}, expected {self._n}")
        return out

    def apply(self, r: Any) -> np.ndarray:
        """Apply the sweep to a flat or ``(T, n)`` right-hand side; returns flat ``x``."""
        R = self._reshape(r)
        T = self._T
        x = np.empty_like(R)
        if self._sweep == "jacobi":
            for t in range(T):
                x[t] = self._solve(t, R[t])
        elif self._sweep == "forward":
            for t in range(T):
                rhs = R[t] if t == 0 else R[t] - self._act(self._lower, t, x[t - 1])
                x[t] = self._solve(t, rhs)
        elif self._sweep == "backward":
            for t in range(T - 1, -1, -1):
                rhs = R[t] if t == T - 1 else R[t] - self._act(self._upper, t, x[t + 1])
                x[t] = self._solve(t, rhs)
        else:
            z = np.empty_like(R)
            for t in range(T):
                rhs = R[t] if t == 0 else R[t] - self._act(self._lower, t, z[t - 1])
                z[t] = self._solve(t, rhs)
            x[T - 1] = z[T - 1]
            for t in range(T - 2, -1, -1):
                x[t] = z[t] - self._solve(t, self._act(self._upper, t, x[t + 1]))
        out = x.ravel()
        if not np.isfinite(out).all():
            raise StackedNewtonError("Nonfinite structured preconditioner action")
        return out

    def as_linear_operator(self) -> spla.LinearOperator:
        """SciPy ``LinearOperator`` wrapping :meth:`apply`."""
        op = spla.LinearOperator(self.shape, matvec=self.apply, dtype=float)
        op.memory_bytes = int(getattr(self, "memory_bytes", 0))  # type: ignore[attr-defined]
        return op


def _as_operator(obj: Any, shape: tuple[int, int] | None = None) -> spla.LinearOperator | None:
    """Coerce ``None``, arrays, sparse matrices, LinearOperators or preconditioner objects."""
    if obj is None:
        return None
    mem = getattr(obj, "memory_bytes", None)
    if mem is None:
        if sp.issparse(obj):
            mem = int(getattr(obj, "data", np.empty(0)).nbytes +
                      getattr(obj, "indices", np.empty(0)).nbytes +
                      getattr(obj, "indptr", np.empty(0)).nbytes)
        elif isinstance(obj, np.ndarray):
            mem = int(obj.nbytes)
    if hasattr(obj, "as_linear_operator"):
        obj = obj.as_linear_operator()
    op = spla.aslinearoperator(obj)
    if mem is not None and not hasattr(op, "memory_bytes"):
        op.memory_bytes = int(mem)  # type: ignore[attr-defined]
    if shape is not None and tuple(op.shape) != tuple(shape):
        raise ValueError(f"operator has shape {op.shape}, expected {shape}")
    return op


# ---------------------------------------------------------------------------
# Krylov adapter with true-residual reporting
# ---------------------------------------------------------------------------
def _relative_tolerance_keyword(solver: Callable, rtol: float) -> dict[str, float]:
    """``{"rtol": rtol}`` for SciPy >= 1.12, ``{"tol": rtol}`` for the older signature.

    ``pyproject.toml`` admits SciPy 1.10, whose ``lgmres``/``gmres`` take ``tol``
    (``rtol`` was added in 1.12 and ``tol`` later removed); the signature decides.
    """
    try:
        params = inspect.signature(solver).parameters
    except (TypeError, ValueError):
        return {"rtol": rtol}
    if "rtol" in params or "tol" not in params:
        return {"rtol": rtol}
    return {"tol": rtol}


def preconditioned_lgmres(operator: Any, rhs: Any, M: Any = None, *, side: str = "right",
                          method: str = "lgmres", rtol: float = 1e-8, atol: float = 0.0,
                          inner_m: int = 40, outer_k: int = 6, maxiter: int = 35,
                          callback: Callable | None = None, x0: Any = None
                          ) -> tuple[np.ndarray, int, float]:
    """Solve ``operator @ d = rhs`` by LGMRES (or restarted GMRES) with an explicit side.

    Returns ``(direction, info, true_residual)`` where ``info`` is SciPy's status
    (0 converged, > 0 iteration cap reached, < 0 breakdown) and ``true_residual``
    is ``|operator @ direction - rhs|_2`` recomputed in original coordinates for
    the direction actually returned. SciPy's callbacks fire before each outer
    residual check, so when the cap is exhausted the last callback never saw the
    returned direction; the recomputed value is therefore the only trustworthy
    record of the linear error.

    ``side="right"`` solves ``(A M) y = rhs`` and returns ``d = M y`` (the Krylov
    residual is then the true residual; the callback receives ``y``);
    ``side="left"`` passes ``M`` to SciPy, which builds the Krylov space on ``M A``
    but still checks the true residual at outer iterations. Right preconditioning
    does not accept ``x0``. ``method="gmres"`` uses ``restart=inner_m`` cycles; it
    is an explicit option, not an automatic fallback when LGMRES stalls (the caller
    sees ``info`` and the true residual and decides). The relative tolerance is
    passed as ``rtol`` (SciPy >= 1.12) or ``tol`` (older SciPy), whichever the
    installed signature accepts; the callback timing described above was verified
    on SciPy 1.18.
    """
    if side not in ("left", "right"):
        raise ValueError("side must be 'left' or 'right'")
    if method not in ("lgmres", "gmres"):
        raise ValueError("method must be 'lgmres' or 'gmres'")
    inner_m = _check_positive_int(inner_m, "inner_m")
    outer_k = _check_positive_int(outer_k, "outer_k", minimum=0)
    maxiter = _check_positive_int(maxiter, "maxiter")
    rtol = float(rtol)
    atol = float(atol)
    if not np.isfinite(rtol) or rtol < 0.0 or not np.isfinite(atol) or atol < 0.0:
        raise ValueError("rtol and atol must be finite and nonnegative")
    A = _as_operator(operator)
    if A is None:
        raise ValueError("operator cannot be None")
    b = np.asarray(rhs, dtype=float).ravel()
    if b.size != A.shape[0]:
        raise ValueError(f"rhs has {b.size} entries, operator expects {A.shape[0]}")
    Mop = _as_operator(M, A.shape)
    if side == "right" and Mop is not None and x0 is not None:
        raise ValueError("right preconditioning expects the solver's zero Krylov guess (x0=None)")

    def run(op, precond):
        if method == "lgmres":
            solver = spla.lgmres
            return solver(op, b, x0=x0, M=precond, atol=atol, maxiter=maxiter, inner_m=inner_m,
                          outer_k=outer_k, callback=callback, **_relative_tolerance_keyword(solver, rtol))
        solver = spla.gmres
        return solver(op, b, x0=x0, M=precond, atol=atol, restart=inner_m, maxiter=maxiter,
                      callback=callback, callback_type="x" if callback is not None else None,
                      **_relative_tolerance_keyword(solver, rtol))

    if side == "left" or Mop is None:
        direction, info = run(A, Mop)
    else:
        right = spla.LinearOperator(A.shape, matvec=lambda v: A @ (Mop @ v), dtype=float)
        transformed, info = run(right, None)
        direction = Mop @ np.asarray(transformed, dtype=float)
    direction = np.asarray(direction, dtype=float).ravel()
    if np.isfinite(direction).all():
        true_residual = float(np.linalg.norm(A @ direction - b))
    else:
        true_residual = float("inf")
    return direction, int(info), true_residual


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StackedNewtonResult:
    """Outcome of :func:`solve_stacked_newton_krylov`.

    Attributes
    ----------
    path : pd.DataFrame, shape (T, n_vars)
        Solved trajectory for t = 1..T (index name ``t``). The solver builds it on a
        read-only array, so in-place edits (``path.iloc[0, 0] = ...``) raise; treat it
        as read-only and use :meth:`to_dataframe` or :meth:`to_numpy` for a copy.
    converged : bool
        True only when the scale-aware residual and step tests both passed.
    iterations : int
        Accepted Newton steps (a MINPACK pre-solve, if any, counts as none).
    residual_norm : float
        Max-norm of the stacked residual at the returned path.
    initial_residual_norm : float
        Max-norm of the residual at the initial guess.
    terminal_error : float
        ``max |y_T - y_end|``, as in :class:`PerfectForesightResult`.
    linear_history : tuple of read-only dicts
        One record per linear solve (``dict(record)`` gives a mutable copy): ``newton_iteration``, ``residual_before``,
        ``krylov_outer_iterations`` (LGMRES outer iterations entered),
        ``krylov_status``, ``true_linear_residual`` (2-norm of ``J d + F`` for the
        returned direction), ``requested_tolerance`` (``eta |F|_2``),
        ``rhs_norm`` (``|F|_2``), ``direction_norm``, ``step``, ``backtracks``,
        ``residual`` (after the step), ``seconds_linear`` and ``seconds`` (elapsed at the
        accepted step); a final ``convergence_check`` record has ``step = 0``; a record
        that ends the solve carries ``line_search_failed = True`` (``step`` is then the
        last trial step) or ``linear_solve_failed = True`` with the ``error`` text; a
        MINPACK pre-solve (``direct_below``) prepends
        ``{"method": "MINPACK", "evaluations", "residual"}``. With ``step_tol=None``
        no convergence-check solve is made.
    preconditioner : str
        Name of the preconditioner used.
    variable_names : tuple of str
    metadata : dict
        Solver settings, ``y_init``, ``y_end``, ``exogenous_path``, ``jvp_method``,
        ``tolerance_scale`` (the residual scale ``s``), ``seconds``, ``linear_solves``
        and ``converged_by`` (``"residual_and_step"``, ``"residual"`` when
        ``step_tol=None``, or the failure cause listed in :class:`StackedNewtonError`).
    """

    path: pd.DataFrame
    converged: bool
    iterations: int
    residual_norm: float
    initial_residual_norm: float
    terminal_error: float
    linear_history: tuple[Mapping[str, Any], ...] = ()
    preconditioner: str = "none"
    variable_names: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_periods(self) -> int:
        """Horizon T (rows of ``path``)."""
        return int(len(self.path))

    @property
    def n_vars(self) -> int:
        """Variables per date (columns of ``path``)."""
        return int(self.path.shape[1])

    def to_numpy(self) -> np.ndarray:
        """The trajectory as a ``(T, n_vars)`` array copy."""
        return self.path.to_numpy(dtype=float, copy=True)

    def to_dataframe(self) -> pd.DataFrame:
        """The trajectory as a DataFrame copy."""
        return self.path.copy()

    def to_frame(self) -> pd.DataFrame:
        """Alias of :meth:`to_dataframe` (matches :class:`PerfectForesightResult`)."""
        return self.path.copy()

    def __getitem__(self, key: str) -> pd.Series:
        """A trajectory column by variable name, or a result attribute by name."""
        if isinstance(key, str):
            if hasattr(self, key):
                return getattr(self, key)
            if key in self.path.columns:
                return self.path[key]
        raise KeyError(f"Variable or attribute {key!r} not found in StackedNewtonResult.")

    def linear_history_frame(self) -> pd.DataFrame:
        """The linear history as a DataFrame (one row per linear solve)."""
        if not self.linear_history:
            return pd.DataFrame()
        return pd.DataFrame([dict(h) for h in self.linear_history])

    def krylov_outer_iterations(self) -> tuple[int, ...]:
        """LGMRES outer iterations entered at each Newton step."""
        return tuple(int(h.get("krylov_outer_iterations", 0)) for h in self.linear_history
                     if "krylov_outer_iterations" in h)

    def summary(self) -> str:
        """Plain-text convergence summary."""
        outer = self.krylov_outer_iterations()
        seconds = self.metadata.get("seconds", float("nan"))
        lines = [
            "STACKED NEWTON-KRYLOV RESULT",
            "=" * 72,
            f"Convergence status  : {'CONVERGED' if self.converged else 'FAILED'}",
            f"Newton steps        : {self.iterations}",
            f"Linear solves       : {len(outer)} (outer iterations {list(outer)})",
            f"Residual norm       : {self.residual_norm:.4e}  (initial guess: {self.initial_residual_norm:.4e})",
            f"Terminal error      : {self.terminal_error:.4e}",
            f"Preconditioner      : {self.preconditioner}",
            f"Horizon / variables : {self.n_periods} periods, {self.n_vars} variables",
            f"Seconds             : {seconds:.3f}" if np.isfinite(seconds) else "Seconds             : n/a",
            "=" * 72,
        ]
        return "\n".join(lines)

    def to_markdown(self, *, head: int | None = None, index: bool = True, **kwargs: Any) -> str:
        """Render the trajectory (or its first ``head`` rows) as a Markdown table."""
        df = self.path.head(head) if head is not None else self.path
        return df_to_markdown(df, index=index, **kwargs)

    def to_latex(self, *, head: int | None = None, index: bool = True, **kwargs: Any) -> str:
        """Render the trajectory as a LaTeX tabular."""
        df = self.path.head(head) if head is not None else self.path
        return df_to_latex(df, index=index, **kwargs)

    def to_typst(self, *, head: int | None = None, index: bool = True, **kwargs: Any) -> str:
        """Render the trajectory as a Typst table."""
        df = self.path.head(head) if head is not None else self.path
        return df_to_typst(df, index=index, **kwargs)

    def to_perfect_foresight_result(self):
        """Convert to :class:`puremacro.dsge.PerfectForesightResult` (same field semantics)."""
        from puremacro.dsge.perfect_foresight import PerfectForesightResult

        return PerfectForesightResult(
            path=self.path.copy(), converged=bool(self.converged), iterations=int(self.iterations),
            residual_norm=float(self.residual_norm), terminal_error=float(self.terminal_error),
            variable_names=tuple(self.variable_names),
            initial_residual_norm=float(self.initial_residual_norm),
            linear_solver="krylov",
            solver_diagnostics=dict(self.metadata))

    def to_mcp_result(self):
        """Convert an MCP stacked Newton-Krylov outcome to :class:`puremacro.dsge.MCPResult`."""
        from puremacro.dsge.perfect_foresight import MCPResult

        kkt = dict(self.metadata.get("kkt_audit") or {})
        binding = {str(k): list(v) for k, v in (self.metadata.get("binding_periods") or kkt.get("binding_periods") or {}).items()}
        comp_prod = float(self.metadata.get("complementarity_residual", kkt.get("complementarity_product", 0.0)))
        mcp_feas = float(self.metadata.get("physical_mcp_feasibility", kkt.get("mcp_feasibility", 0.0)))
        residuals_arr = np.asarray(
            self.metadata.get("residual_matrix", np.zeros((self.n_periods, self.n_vars))),
            dtype=float,
        )
        return MCPResult(
            path=self.path.copy(),
            converged=bool(self.converged),
            iterations=int(self.iterations),
            residuals=residuals_arr,
            binding_periods=binding,
            residual_norm=float(self.residual_norm),
            terminal_error=float(self.terminal_error),
            complementarity_residual=comp_prod,
            variable_names=tuple(self.variable_names),
            initial_residual_norm=float(self.initial_residual_norm),
            physical_mcp_feasibility=mcp_feas,
            physical_complementarity_residual=comp_prod,
            physical_residual_norm=float(kkt.get("kkt_residual", self.residual_norm)),
            linear_solver="krylov",
            solver_diagnostics=dict(self.metadata),
        )

    def plot(self, variables: Sequence[str] | None = None, *, ax=None, title: str | None = None,
             xlabel: str = "Period (t)", ylabel: str = "Level", **kwargs: Any):
        """Plot trajectories in the package's black-and-white publication style."""
        from puremacro.plot import _new_ax
        from puremacro.plotting.bw_style import bw_colors, bw_linestyles

        if variables is not None:
            cols = [v for v in variables if v in self.path.columns]
            if not cols:
                raise ValueError(f"None of requested variables {list(variables)} found in {list(self.path.columns)}")
        else:
            cols = list(self.path.columns)
        fig, ax = _new_ax(ax)
        colors = bw_colors(len(cols))
        styles = bw_linestyles(len(cols))
        for i, col in enumerate(cols):
            ax.plot(self.path.index, self.path[col], label=str(col), color=colors[i],
                    linestyle=styles[i], linewidth=1.3, **kwargs)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, linestyle=":", linewidth=0.5, color="0.7", alpha=0.7)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title if title is not None else "Stacked Newton-Krylov transition")
        ax.legend(loc="best", frameon=False)
        return fig


@dataclass(frozen=True)
class HorizonComparison:
    """Horizon-doubling acceptance record from :func:`compare_horizons`.

    ``max_abs_difference`` is ``max_{t <= periods} |y^short_t - y^long_t|`` over all
    variables; ``passed`` is ``max_abs_difference <= tolerance``. ``variable_differences``
    holds the same maximum per variable, ``worst_variable``/``worst_period`` locate it
    (period is 1-based).
    """

    periods: int
    short_horizon: int
    long_horizon: int
    max_abs_difference: float
    tolerance: float
    passed: bool
    variable_names: tuple[str, ...] = ()
    variable_differences: tuple[float, ...] = ()
    worst_variable: str = ""
    worst_period: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dataframe(self) -> pd.DataFrame:
        """Per-variable maximum absolute difference over the comparison window."""
        names = list(self.variable_names) or [f"y_{i}" for i in range(len(self.variable_differences))]
        df = pd.DataFrame({"variable": names, "max_abs_difference": list(self.variable_differences)})
        df["passed"] = df["max_abs_difference"] <= self.tolerance
        return df.set_index("variable")

    def summary(self) -> str:
        """One-line verdict with the statistic, tolerance and worst variable and date."""
        status = "PASSED" if self.passed else "FAILED"
        return (f"Horizon comparison {status}: max |y^{self.short_horizon} - y^{self.long_horizon}| "
                f"over the first {self.periods} periods = {self.max_abs_difference:.4e} "
                f"(tolerance {self.tolerance:.1e}; worst {self.worst_variable!r} at t={self.worst_period}).")

    def to_markdown(self, **kwargs: Any) -> str:
        """Per-variable table of :meth:`to_dataframe` as Markdown."""
        return df_to_markdown(self.to_dataframe(), **kwargs)

    def to_latex(self, **kwargs: Any) -> str:
        """Per-variable table of :meth:`to_dataframe` as a LaTeX tabular."""
        return df_to_latex(self.to_dataframe(), **kwargs)

    def to_typst(self, **kwargs: Any) -> str:
        """Per-variable table of :meth:`to_dataframe` as a Typst table."""
        return df_to_typst(self.to_dataframe(), **kwargs)


# ---------------------------------------------------------------------------
# Newton-Krylov harness
# ---------------------------------------------------------------------------
def _build_block_preconditioner(
    A: Any,
    B: Any,
    C: Any,
    T: int,
    method: str,
    time_block: int | None,
    *,
    ilu_drop_tol: float = 1e-4,
    ilu_fill_factor: float = 10.0,
) -> tuple[BlockTridiagonalPreconditioner, bool]:
    """Build a block preconditioner; on a singular block-Thomas pivot or ILU failure fall back to SuperLU.

    Returns ``(operator, fell_back)``. Raises :class:`StackedNewtonError` when the
    stacked matrix itself cannot be factored (both methods fail).
    """
    if method == "thomas":
        try:
            return BlockTridiagonalPreconditioner(A, B, C, T, method="thomas", time_block=time_block), False
        except _SingularPivotError:
            pass
    elif method == "spilu":
        try:
            return (
                BlockTridiagonalPreconditioner(
                    A, B, C, T, method="spilu", time_block=time_block,
                    ilu_drop_tol=ilu_drop_tol, ilu_fill_factor=ilu_fill_factor,
                ),
                False,
            )
        except ValueError:
            pass
    try:
        return BlockTridiagonalPreconditioner(A, B, C, T, method="splu", time_block=time_block), method in ("thomas", "spilu")
    except ValueError as exc:
        raise StackedNewtonError(
            f"the block-tridiagonal preconditioner cannot be built: {exc}; the (block-masked) stacked "
            "matrix is singular at the expansion point, so supply a structured preconditioner or "
            "preconditioner=None") from exc


def _use_sparse_preconditioner_path(problem: StackedProblem, preconditioner: str) -> bool:
    """Select sparse CSR/CSC preconditioner assembly to eliminate O(T n^2) dense memory."""
    if preconditioner in ("steady_ilu", "current_ilu"):
        return True
    if problem.block_format == "sparse":
        return True
    if problem.block_format == "dense":
        return False
    # block_format == "auto": keep dense block-Thomas below n_vars=64 for exact legacy names,
    # and switch automatically to sparse CSC assembly/factorization at n_vars >= 64.
    if preconditioner == "steady_splu":
        return problem.effective_block_format == "sparse"
    return problem.n_vars >= _AUTO_SPARSE_NVARS_THRESHOLD and problem.effective_block_format == "sparse"


def _sparse_triplet_equal(
    blocks_a: tuple[Sequence[sp.csr_matrix], Sequence[sp.csr_matrix], Sequence[sp.csr_matrix]],
    blocks_b: tuple[Sequence[sp.csr_matrix], Sequence[sp.csr_matrix], Sequence[sp.csr_matrix]],
) -> bool:
    for seq_a, seq_b in zip(blocks_a, blocks_b):
        if len(seq_a) != len(seq_b):
            return False
        for ma, mb in zip(seq_a, seq_b):
            if ma.shape != mb.shape or ma.nnz != mb.nnz:
                return False
            if not (
                np.array_equal(ma.indptr, mb.indptr)
                and np.array_equal(ma.indices, mb.indices)
                and np.array_equal(ma.data, mb.data)
            ):
                return False
    return True


def _resolve_preconditioner(
    problem: StackedProblem,
    preconditioner: Any,
    time_block: int | None,
    initial_x: np.ndarray | None = None,
    prec_state: dict[str, int] | None = None,
    *,
    ilu_drop_tol: float = 1e-4,
    ilu_fill_factor: float = 10.0,
) -> tuple[str, Callable[[np.ndarray], spla.LinearOperator | None]]:
    """Return ``(name, factory)`` with ``factory(x) -> LinearOperator | None``.

    Bad option values raise ``ValueError``/``TypeError``; a steady-state matrix that
    cannot be factored raises :class:`StackedNewtonError` (the caller attaches the state).
    """
    if prec_state is None:
        prec_state = {"builds": 0, "reuses": 0, "invalidations": 0}
    T = problem.n_periods
    if preconditioner is None or (isinstance(preconditioner, str) and preconditioner == "none"):
        return "none", lambda x: None
    if isinstance(preconditioner, str):
        if preconditioner not in _PRECONDITIONER_NAMES:
            raise ValueError(f"unknown preconditioner {preconditioner!r}; expected one of "
                             f"{_PRECONDITIONER_NAMES}, a LinearOperator, a preconditioner object "
                             "or a factory callable")
        use_sparse_path = _use_sparse_preconditioner_path(problem, preconditioner)
        if preconditioner in ("current_block_tridiagonal", "current_ilu"):
            curr_method = (
                "spilu"
                if preconditioner == "current_ilu"
                else ("splu" if use_sparse_path else "thomas")
            )
            if use_sparse_path:
                cached_sp_blocks: tuple[list[sp.csr_matrix], list[sp.csr_matrix], list[sp.csr_matrix]] | None = None
                cached_sp_active: tuple[tuple[str, ...], ...] | None = None
                cached_sp_operator: spla.LinearOperator | None = None

                def factory_current_sparse(x):
                    nonlocal cached_sp_blocks, cached_sp_active, cached_sp_operator
                    curr_active = problem.active_set(x) if problem.has_mcp else ()
                    A_s, B_s, C_s = problem.sparse_current_blocks(x)
                    sp_blocks = (A_s, B_s, C_s)
                    if (
                        cached_sp_blocks is not None
                        and curr_active == cached_sp_active
                        and _sparse_triplet_equal(sp_blocks, cached_sp_blocks)
                    ):
                        prec_state["reuses"] += 1
                        return cached_sp_operator
                    if cached_sp_operator is not None:
                        prec_state["invalidations"] += 1
                    pre, _ = _build_block_preconditioner(
                        A_s, B_s, C_s, T, curr_method, time_block,
                        ilu_drop_tol=ilu_drop_tol, ilu_fill_factor=ilu_fill_factor,
                    )
                    prec_state["builds"] += 1
                    cached_sp_blocks = (
                        [m.copy() for m in A_s],
                        [m.copy() for m in B_s],
                        [m.copy() for m in C_s],
                    )
                    cached_sp_active = curr_active
                    cached_sp_operator = pre.as_linear_operator()
                    return cached_sp_operator

                return preconditioner, factory_current_sparse

            cached_blocks: tuple[np.ndarray, ...] | None = None
            cached_active: tuple[tuple[str, ...], ...] | None = None
            cached_operator: spla.LinearOperator | None = None

            def factory_current(x):
                nonlocal cached_blocks, cached_active, cached_operator
                curr_active = problem.active_set(x) if problem.has_mcp else ()
                A, B, C = problem.current_blocks(x)
                blocks = (A, B, C)
                if (
                    cached_blocks is not None
                    and curr_active == cached_active
                    and all(
                        a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)
                        for a, b in zip(blocks, cached_blocks)
                    )
                ):
                    prec_state["reuses"] += 1
                    return cached_operator
                if cached_operator is not None:
                    prec_state["invalidations"] += 1
                pre, _ = _build_block_preconditioner(
                    A, B, C, T, curr_method, time_block,
                    ilu_drop_tol=ilu_drop_tol, ilu_fill_factor=ilu_fill_factor,
                )
                prec_state["builds"] += 1
                cached_blocks = tuple(a.copy() for a in blocks)
                cached_active = curr_active
                cached_operator = pre.as_linear_operator()
                return cached_operator
            return preconditioner, factory_current
        if not problem.has_mcp and not problem.has_terminal_policy:
            if use_sparse_path:
                A_sp0, B_sp0, C_sp0 = problem.steady_sparse_blocks()
                steady_method = "spilu" if preconditioner == "steady_ilu" else "splu"
                eff_tb_sp = (1 if time_block is None else time_block) if preconditioner == "time_block_jacobi" else time_block
                pre, fell_back = _build_block_preconditioner(
                    A_sp0, B_sp0, C_sp0, T, steady_method, eff_tb_sp,
                    ilu_drop_tol=ilu_drop_tol, ilu_fill_factor=ilu_fill_factor,
                )
                fallback_tag = ", ilu_fallback]" if (fell_back and steady_method == "spilu") else ", thomas_pivot_fallback]"
            else:
                A, B, C = problem.steady_blocks()
                if preconditioner == "steady_block_tridiagonal":
                    pre, fell_back = _build_block_preconditioner(A, B, C, T, "thomas", time_block)
                elif preconditioner == "steady_splu":
                    pre, fell_back = _build_block_preconditioner(A, B, C, T, "splu", time_block)
                else:  # time_block_jacobi
                    pre, fell_back = _build_block_preconditioner(
                        A, B, C, T, "thomas", 1 if time_block is None else time_block
                    )
                fallback_tag = ", thomas_pivot_fallback]"
            prec_state["builds"] += 1
            name = pre.name[:-1] + fallback_tag if fell_back else pre.name
            op = pre.as_linear_operator()
            first_steady = [True]

            def factory_steady(x):
                if first_steady[0]:
                    first_steady[0] = False
                else:
                    prec_state["reuses"] += 1
                return op
            return name, factory_steady

        if preconditioner == "steady_ilu":
            method = "spilu"
        elif preconditioner == "steady_splu" or use_sparse_path:
            method = "splu"
        else:
            method = "thomas"
        eff_tb = (1 if time_block is None else time_block) if preconditioner == "time_block_jacobi" else time_block
        block_getter = problem.sparse_preconditioner_blocks if use_sparse_path else problem.preconditioner_blocks

        def _build_for_state(x_vec: np.ndarray):
            act = problem.active_set(x_vec) if problem.has_mcp else ()
            if problem.has_terminal_policy:
                D_term = problem.terminal_derivative(problem.reshape(x_vec)[-1])
                term_bytes = np.ascontiguousarray(D_term).tobytes()
            else:
                D_term = None
                term_bytes = b""
            A_m, B_m, C_m = block_getter(
                x_vec, active_set=act, terminal_derivative=D_term, use_active_rows=True
            )
            try:
                pre_obj, fb = _build_block_preconditioner(
                    A_m, B_m, C_m, T, method, eff_tb,
                    ilu_drop_tol=ilu_drop_tol, ilu_fill_factor=ilu_fill_factor,
                )
            except StackedNewtonError:
                if not problem.has_mcp:
                    raise
                A_f, B_f, C_f = block_getter(
                    x_vec, active_set=act, terminal_derivative=D_term, use_active_rows=False
                )
                pre_obj, fb = _build_block_preconditioner(
                    A_f, B_f, C_f, T, method, eff_tb,
                    ilu_drop_tol=ilu_drop_tol, ilu_fill_factor=ilu_fill_factor,
                )
            return (act, term_bytes), pre_obj, fb

        x0 = initial_x if initial_x is not None else problem.linear_initial_path().ravel()
        cached_key, pre0, fell_back0 = _build_for_state(x0)
        prec_state["builds"] += 1
        fb_suffix = ", ilu_fallback]" if (fell_back0 and method == "spilu") else ", thomas_pivot_fallback]"
        name = pre0.name[:-1] + fb_suffix if fell_back0 else pre0.name
        cached_op: spla.LinearOperator | None = pre0.as_linear_operator()
        first_call = [initial_x is not None]

        def factory_active(x):
            nonlocal cached_key, cached_op
            curr_act = problem.active_set(x) if problem.has_mcp else ()
            if problem.has_terminal_policy:
                D_term = problem.terminal_derivative(problem.reshape(x)[-1])
                curr_term_bytes = np.ascontiguousarray(D_term).tobytes()
            else:
                D_term = None
                curr_term_bytes = b""
            smooth_mcp = bool(problem.has_mcp and problem._mcp_smoothing > 0.0)
            curr_key = (curr_act, curr_term_bytes)
            if not smooth_mcp and curr_key == cached_key and cached_op is not None:
                if first_call[0]:
                    first_call[0] = False
                else:
                    prec_state["reuses"] += 1
                return cached_op
            if smooth_mcp and first_call[0] and cached_op is not None:
                first_call[0] = False
                return cached_op
            first_call[0] = False
            prec_state["invalidations"] += 1
            _, pre_now, _ = _build_for_state(x)
            prec_state["builds"] += 1
            cached_key = curr_key
            cached_op = pre_now.as_linear_operator()
            return cached_op

        return name, factory_active
    if hasattr(preconditioner, "as_linear_operator") or isinstance(preconditioner, spla.LinearOperator) \
            or sp.issparse(preconditioner) or isinstance(preconditioner, np.ndarray):
        op = _as_operator(preconditioner, (problem.n, problem.n))
        op_name = getattr(preconditioner, "name", None)
        if not op_name:
            op_name = "LinearOperator" if isinstance(preconditioner, spla.LinearOperator) else type(preconditioner).__name__
        return str(op_name), lambda x: op
    if callable(preconditioner):
        def factory_user(x):
            return _as_operator(preconditioner(x), (problem.n, problem.n))
        return getattr(preconditioner, "__name__", "factory"), factory_user
    raise TypeError("preconditioner must be a name, None, a LinearOperator, a preconditioner "
                    "object with as_linear_operator() or a factory callable")


def _step_test_message(res: float, res_bound: float, step_norm: float, step_bound: float, reason: str) -> str:
    return (f"Newton step test failed: the residual {res:.3g} meets tol * s = {res_bound:.3g}, but the "
            f"Newton step {step_norm:.3g} exceeds step_tol * max(1, |Y|_inf) = {step_bound:.3g} and {reason}. "
            "The residual may be at its noise floor (an inner iterative solve or finite-difference noise); "
            "pass step_tol=None to accept on the residual alone, or a larger step_tol.")


def solve_stacked_newton_krylov(
    problem: StackedProblem,
    Y0: Any = None,
    *,
    preconditioner: Any = "steady_block_tridiagonal",
    tol: float = 1e-8,
    max_iter: int = 50,
    forcing: tuple[float, float] = (1e-5, 0.1),
    krylov_method: str = "lgmres",
    inner_m: int = 40,
    outer_k: int = 6,
    krylov_maxiter: int = 35,
    side: str = "right",
    max_log_move: float | None = 0.75,
    dampening: float = 1.0,
    line_search: bool = True,
    max_backtracks: int = 23,
    step_tol: float | None = _STEP_TOL,
    jacobian_scale: float | None = None,
    direct_below: int = 0,
    time_block: int | None = None,
    ilu_drop_tol: float = 1e-4,
    ilu_fill_factor: float = 10.0,
    mcp: bool = False,
    mcp_bounds: Mapping[str | int, tuple[float | None, float | None]] | None = None,
    mcp_equations: Mapping[str | int, int | tuple[int, float]] | None = None,
    surprise: bool = False,
    surprise_horizon: int | None = None,
    progress: Callable | None = None,
    checkpoint: Callable | None = None,
) -> StackedNewtonResult:
    """Solve a :class:`StackedProblem` by inexact Newton with preconditioned LGMRES.

    Parameters
    ----------
    problem : StackedProblem
    Y0 : array_like, optional
        Initial path, shape ``(T, n_vars)`` or flat. Default: linear interpolation
        from ``y_init`` to ``y_end`` (the :func:`solve_perfect_foresight` guess).
    preconditioner : str, None, LinearOperator, preconditioner object or callable
        ``"steady_block_tridiagonal"`` (default; exact block-Thomas inverse of the
        steady-state stacked Jacobian, falling back to SuperLU when a leading
        block pivot is singular, in which case the recorded name ends in
        ``thomas_pivot_fallback``), ``"steady_splu"`` (same, SuperLU),
        ``"time_block_jacobi"`` (steady blocks, ``time_block`` dates per block,
        default 1), ``"current_block_tridiagonal"`` (refactored from the current
        date blocks at every Newton step: an exact Newton direction in one Krylov
        cycle at O(3 n) equation calls per date), ``"none"`` or ``None``; or a
        ready operator (anything with ``as_linear_operator()`` or accepted by
        ``scipy.sparse.linalg.aslinearoperator``); or a factory ``f(Y_flat) ->
        operator`` evaluated at every Newton iterate.
    tol : float
        Residual tolerance; convergence requires ``|F|_inf <= tol * jacobian_scale``
        and, unless ``step_tol=None``, a Newton step below ``step_tol * max(1, |Y|_inf)``.
    max_iter : int
        Maximum accepted Newton steps.
    forcing : (eta_min, eta_max)
        Inexact-Newton forcing bounds: ``eta = max(eta_min, min(eta_max, sqrt(|F|_inf / s)))``.
    krylov_method : {"lgmres", "gmres"}
        Krylov method for every linear solve; ``"gmres"`` is an explicit choice,
        not an automatic fallback.
    inner_m, outer_k, krylov_maxiter : int
        LGMRES inner dimension, augmentation vectors and outer iteration cap
        (defaults 40, 6, 35); for GMRES ``inner_m`` is the restart length. A
        direction returned at the cap is not an error: its status and true linear
        residual are recorded and it is line-searched like any other direction; the
        solve fails only if that ends in a failed line search or the iteration limit.
    side : {"right", "left"}
    max_log_move : float or None
        Bound on the move per step in path units,
        ``step = min(1, max_log_move * max(1, |Y|_inf) / |d|_inf)``. Whenever
        ``|Y|_inf <= 1`` this bounds the absolute move; the relative form keeps a
        model written in levels of order 1e3 or 1e4 converging in the same number of
        Newton steps. ``None`` disables the bound.
    line_search : bool
        Armijo backtracking on ``|F|_2^2`` (``False`` takes the bounded full step
        as long as the residual is finite).
    dampening : float
        Maximum initial step fraction in ``(0, 1]``, additionally limited by
        ``max_log_move``. Acceptance still checks the full Newton direction.
    max_backtracks : int
        Halvings of the step in the line search (default 23, i.e. 24 trial
        evaluations).
    step_tol : float or None
        Relative Newton-step tolerance of the convergence test (default 1e-10, the
        :func:`solve_perfect_foresight` constant). ``None`` (or ``inf``) drops the
        step test and accepts as soon as ``|F|_inf <= tol * s``, without a final
        linear solve; the untouched initial guess is then returned when it already
        meets the tolerance.
    jacobian_scale : float, optional
        Residual scale ``s``; default ``max(1, max |steady blocks|)``. Pass ``1.0``
        for an absolute residual criterion or to skip the steady-block evaluation;
        together with ``step_tol=None`` the solve then accepts as soon as
        ``|F|_inf <= tol``.
    direct_below : int
        Try MINPACK ``hybr`` first when the stacked system has at most this many
        unknowns and keep it when it lowers the residual (the default 0 keeps every
        solve on the Krylov path).
    time_block : int, optional
        Block length for the named block-Jacobi preconditioners.
    progress : callable, optional
        Receives the per-step record and, every ten seconds inside a linear solve,
        a ``{"phase": "linear_solve", ...}`` record.
    checkpoint : callable, optional
        ``checkpoint(Y_flat_copy, record)`` after every accepted step.

    Returns
    -------
    StackedNewtonResult

    Raises
    ------
    StackedNewtonError
        Failed line search, iteration limit, a residual that meets the tolerance
        while the step test cannot be met (``step_test_failure``), an error or a
        nonfinite value inside a linear solve (Jacobian product or preconditioner
        application: ``linear_solve_failure``), a nonfinite direction, or a
        preconditioner that cannot be built (including a steady-state stacked matrix
        that cannot be factored). ``.result`` always holds the last state with
        ``converged=False`` and ``metadata["converged_by"]`` naming the cause.
    ValueError, TypeError
        Invalid options or a nonfinite residual at the initial path. A
        ``TypeError`` raised by user callables (for instance a complex-unsafe
        ``equations_fn`` under ``jvp_method="complex"``) propagates unchanged.
    """
    if not isinstance(problem, StackedProblem):
        raise TypeError("problem must be a StackedProblem")
    if mcp or mcp_bounds is not None or mcp_equations is not None:
        if problem.has_mcp:
            raise ValueError("problem already has MCP constraints; do not pass mcp_bounds twice")
        problem = problem.with_mcp(mcp=mcp, mcp_bounds=mcp_bounds, mcp_equations=mcp_equations)
    if surprise:
        return simulate_stacked_surprise_shocks(
            problem,
            horizon=surprise_horizon if surprise_horizon is not None else problem.n_periods,
            preconditioner=preconditioner,
            tol=tol,
            max_iter=max_iter,
            forcing=forcing,
            krylov_method=krylov_method,
            inner_m=inner_m,
            outer_k=outer_k,
            krylov_maxiter=krylov_maxiter,
            side=side,
            max_log_move=max_log_move,
            dampening=dampening,
            line_search=line_search,
            max_backtracks=max_backtracks,
            step_tol=step_tol,
            jacobian_scale=jacobian_scale,
            direct_below=direct_below,
            time_block=time_block,
            ilu_drop_tol=ilu_drop_tol,
            ilu_fill_factor=ilu_fill_factor,
        )
    tol = _check_positive_float(tol, "tol")
    ilu_drop_tol = _check_positive_float(ilu_drop_tol, "ilu_drop_tol")
    ilu_fill_factor = _check_positive_float(ilu_fill_factor, "ilu_fill_factor")
    if ilu_fill_factor < 1.0:
        raise ValueError("ilu_fill_factor must be >= 1.0")
    dampening = _check_positive_float(dampening, "dampening")
    if dampening > 1.0:
        raise ValueError("dampening must lie in (0, 1]")
    if step_tol is None or (isinstance(step_tol, (int, float, np.floating)) and not isinstance(step_tol, bool)
                            and float(step_tol) == float("inf")):
        step_tol = None      # residual-only acceptance
    else:
        step_tol = _check_positive_float(step_tol, "step_tol")
    max_iter = _check_positive_int(max_iter, "max_iter")
    max_backtracks = _check_positive_int(max_backtracks, "max_backtracks", minimum=0)
    direct_below = _check_positive_int(direct_below, "direct_below", minimum=0)
    inner_m = _check_positive_int(inner_m, "inner_m")
    outer_k = _check_positive_int(outer_k, "outer_k", minimum=0)
    krylov_maxiter = _check_positive_int(krylov_maxiter, "krylov_maxiter")
    if krylov_method not in ("lgmres", "gmres"):
        raise ValueError("krylov_method must be 'lgmres' or 'gmres'")
    if side not in ("left", "right"):
        raise ValueError("side must be 'left' or 'right'")
    try:
        eta_min, eta_max = (float(forcing[0]), float(forcing[1]))
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError("forcing must be a pair (eta_min, eta_max)") from exc
    if not (0.0 < eta_min <= eta_max < 1.0):
        raise ValueError("forcing must satisfy 0 < eta_min <= eta_max < 1")
    if max_log_move is not None:
        max_log_move = _check_positive_float(max_log_move, "max_log_move")
    if time_block is not None:
        time_block = _check_positive_int(time_block, "time_block")
        if time_block > problem.n_periods:
            raise ValueError("time_block cannot exceed n_periods")
    if progress is not None and not callable(progress):
        raise TypeError("progress must be callable")
    if checkpoint is not None and not callable(checkpoint):
        raise TypeError("checkpoint must be callable")

    T, n, N = problem.n_periods, problem.n_vars, problem.n
    if Y0 is None:
        x = problem.linear_initial_path().ravel()
    else:
        x = np.array(problem.reshape(np.asarray(Y0, dtype=float)), dtype=float, copy=True).ravel()
        if not np.isfinite(x).all():
            raise ValueError("Y0 must be finite")
    tic = time.perf_counter()
    if jacobian_scale is None:
        if problem.has_mcp or problem.has_terminal_policy:
            jac_scale = 1.0
        elif problem.effective_block_format == "sparse":
            A_sp, B_sp, C_sp = problem.steady_sparse_blocks()
            jac_scale = max(1.0, _norm_inf(A_sp.data), _norm_inf(B_sp.data), _norm_inf(C_sp.data))
        else:
            A, B, C = problem.steady_blocks()
            jac_scale = max(1.0, _norm_inf(A), _norm_inf(B), _norm_inf(C))
    else:
        jac_scale = _check_positive_float(jacobian_scale, "jacobian_scale")
    try:
        f = problem.residual(x)
    except StackedNewtonError as exc:
        raise ValueError("the initial path has a nonfinite residual") from exc
    res = _norm_inf(f)
    initial_res = res
    history: list[dict[str, Any]] = []
    prec_name = preconditioner if isinstance(preconditioner, str) else "unbuilt"
    prec_bytes = int(getattr(preconditioner, "memory_bytes", 0) or 0)
    krylov_basis_bytes = int((inner_m + (outer_k + 2 if krylov_method == "lgmres" else 1)) * N * 8)
    prec_state: dict[str, int] = {"builds": 0, "reuses": 0, "invalidations": 0}
    prec_factory_ref: list[Any] = [None]
    active_set_changes = 0
    prev_active_set: tuple[tuple[str, ...], ...] | None = None

    def build_result(x_now: np.ndarray, f_now: np.ndarray, converged: bool, steps: int,
                     converged_by: str, kkt_info: dict[str, Any] | None = None) -> StackedNewtonResult:
        Y_mut = np.array(x_now.reshape(T, n), dtype=float, copy=True)
        f_eff = f_now
        if converged and problem.has_mcp:
            snap_tol = max(tol, 1e-6)
            snapped = False
            for v_idx, _, _, kind, lb_val, ub_val, _ in problem._mcp_specs:
                for t_idx in range(T):
                    val = float(Y_mut[t_idx, v_idx])
                    if kind == "PINNED" and lb_val is not None and abs(val - lb_val) <= snap_tol:
                        if val != lb_val:
                            Y_mut[t_idx, v_idx] = lb_val
                            snapped = True
                    elif kind == "LOWER" and lb_val is not None and lb_val - snap_tol <= val < lb_val:
                        Y_mut[t_idx, v_idx] = lb_val
                        snapped = True
                    elif kind == "UPPER" and ub_val is not None and ub_val < val <= ub_val + snap_tol:
                        Y_mut[t_idx, v_idx] = ub_val
                        snapped = True
                    elif kind == "TWO_SIDED" and lb_val is not None and ub_val is not None:
                        if lb_val - snap_tol <= val < lb_val:
                            Y_mut[t_idx, v_idx] = lb_val
                            snapped = True
                        elif ub_val < val <= ub_val + snap_tol:
                            Y_mut[t_idx, v_idx] = ub_val
                            snapped = True
            if snapped:
                try:
                    f_snap = problem.residual(Y_mut.ravel())
                    kkt_snap = problem.audit_mcp_kkt(Y_mut.ravel())
                    if _norm_inf(f_snap) <= tol * jac_scale and kkt_snap["kkt_residual"] <= tol * jac_scale:
                        f_eff = f_snap
                        kkt_info = kkt_snap
                    else:
                        Y_mut = np.array(x_now.reshape(T, n), dtype=float, copy=True)
                except StackedNewtonError:
                    Y_mut = np.array(x_now.reshape(T, n), dtype=float, copy=True)
        if problem.has_mcp and kkt_info is None:
            try:
                kkt_info = problem.audit_mcp_kkt(Y_mut.ravel())
            except StackedNewtonError:
                kkt_info = None
        Y = _readonly(Y_mut)
        path = pd.DataFrame(Y, index=pd.RangeIndex(1, T + 1, name="t"),
                            columns=list(problem.variable_names), copy=False)
        pf_obj = prec_factory_ref[0]
        prec_builds = max(
            int(prec_state.get("builds", 0)),
            int(getattr(pf_obj, "builds", 0) or 0),
            int(getattr(preconditioner, "builds", 0) or 0),
        )
        prec_reuses = max(
            int(prec_state.get("reuses", 0)),
            int(getattr(pf_obj, "reuses", 0) or 0),
            int(getattr(preconditioner, "reuses", 0) or 0),
        )
        prec_invals = max(
            int(prec_state.get("invalidations", 0)),
            int(getattr(pf_obj, "invalidations", 0) or 0),
            int(getattr(preconditioner, "invalidations", 0) or 0),
        )
        resolved_block_fmt = (
            problem._effective_block_format
            if problem._effective_block_format is not None
            else (
                problem.block_format
                if problem.block_format in ("sparse", "dense")
                else ("sparse" if problem.n_vars >= _AUTO_SPARSE_NVARS_THRESHOLD else "dense")
            )
        )
        meta: dict[str, Any] = {
            "tol": tol, "tolerance_scale": jac_scale, "step_tol": step_tol,
            "forcing": (eta_min, eta_max), "krylov_method": krylov_method, "inner_m": inner_m,
            "outer_k": outer_k, "krylov_maxiter": krylov_maxiter, "side": side,
            "max_log_move": max_log_move, "line_search": bool(line_search),
            "dampening": dampening,
            "max_backtracks": max_backtracks, "direct_below": direct_below,
            "jvp_method": problem.jvp_method, "n_periods": T, "n_vars": n,
            "block_format": resolved_block_fmt,
            "y_init": _readonly(problem.y_init), "y_end": _readonly(problem.y_end),
            "exogenous_path": _readonly(problem.exogenous_path),
            "seconds": time.perf_counter() - tic,
            "linear_solves": sum(1 for h in history if "krylov_status" in h),
            "operator_builds": int(problem.operator_builds),
            "jvp_evaluations": int(problem.jvp_evaluations),
            "preconditioner_storage_bytes": int(prec_bytes),
            "krylov_basis_bytes": krylov_basis_bytes,
            "process_peak_rss_bytes": _peak_rss_bytes(),
            "converged_by": converged_by,
            "has_mcp": bool(problem.has_mcp),
            "has_terminal_policy": bool(problem.has_terminal_policy),
            "dense_jvp_blocks": 0,
            "active_set_changes": int(active_set_changes),
            "active_set_invalidations": max(int(problem.active_set_invalidations), prec_invals),
            "preconditioner_builds": prec_builds,
            "preconditioner_reuses": prec_reuses,
            "preconditioner_invalidations": prec_invals,
        }
        if problem.has_mcp:
            meta["mcp_specs"] = tuple(problem._mcp_specs)
            meta["residual_matrix"] = _readonly(f_eff.reshape(T, n))
            if kkt_info is not None:
                meta["kkt_audit"] = dict(kkt_info)
                meta["binding_periods"] = dict(kkt_info["binding_periods"])
                meta["complementarity_residual"] = float(kkt_info["complementarity_product"])
                meta["natural_complementarity_residual"] = float(kkt_info["natural_complementarity_residual"])
                meta["physical_mcp_feasibility"] = float(kkt_info["mcp_feasibility"])
                meta["physical_kkt_residual"] = float(kkt_info["kkt_residual"])
        if problem.has_terminal_policy:
            meta["terminal_policy_input"] = _readonly(Y[-1])
            meta["terminal_policy_output"] = _readonly(problem.terminal_value(Y[-1]))
        return StackedNewtonResult(
            path=path, converged=bool(converged), iterations=int(steps),
            residual_norm=_norm_inf(f_eff), initial_residual_norm=float(initial_res),
            terminal_error=float(_norm_inf(Y[-1] - problem.y_end)),
            linear_history=tuple(_FrozenRecord(h) for h in history), preconditioner=prec_name,
            variable_names=tuple(problem.variable_names), metadata=meta)

    try:
        prec_name, prec_factory = _resolve_preconditioner(
            problem, preconditioner, time_block, initial_x=x, prec_state=prec_state,
            ilu_drop_tol=ilu_drop_tol, ilu_fill_factor=ilu_fill_factor,
        )
        prec_factory_ref[0] = prec_factory
    except StackedNewtonError as exc:
        raise StackedNewtonError(
            f"Preconditioner {preconditioner!r} failed before the first Newton iteration: {exc}",
            build_result(x, f, False, 0, "preconditioner_failure")) from exc

    # Optional MINPACK direct solve for tiny stacked systems.
    if direct_below and N <= direct_below and res > tol * jac_scale:
        fs = None
        try:
            small = scipy.optimize.root(problem.residual, x, method="hybr",
                                        options={"xtol": min(tol, 1e-10), "maxfev": max_iter * (N + 1)})
            fs = problem.residual(small.x)
        except (StackedNewtonError,) + _TRIAL_ERRORS:
            fs = None
        if fs is not None and np.isfinite(fs).all() and _norm_inf(fs) < res:
            x, f = np.array(small.x, dtype=float, copy=True), fs
            res = _norm_inf(f)
            history.append({"method": "MINPACK", "evaluations": int(small.nfev), "residual": res})

    converged = False
    converged_by = "iteration_limit"
    steps = 0
    fc = f
    small_res = False
    step_norm = float("nan")
    y_scale = max(1.0, _norm_inf(x))
    for it in range(max_iter + 1):
        kkt_blocked: dict[str, Any] | None = None
        res = _norm_inf(f)
        y_scale = max(1.0, _norm_inf(x))
        small_res = res <= tol * jac_scale
        if small_res and problem.has_mcp:
            kkt_check_early = problem.audit_mcp_kkt(x)
            if kkt_check_early["kkt_residual"] > tol * jac_scale:
                kkt_blocked = kkt_check_early
                small_res = False
        if small_res and step_tol is None:
            converged, converged_by = True, "residual"
            break
        if it == max_iter and not small_res:
            break
        current_active_set = problem.active_set(x) if problem.has_mcp else ()
        active_changed = bool(prev_active_set is not None and current_active_set != prev_active_set)
        if active_changed:
            active_set_changes += 1
            problem.invalidate_derivative_cache()
        prev_active_set = current_active_set
        eta = max(eta_min, min(eta_max, math.sqrt(res / jac_scale)))
        rhs_norm = float(np.linalg.norm(f))
        try:
            M = prec_factory(x)
            if M is not None:
                prec_bytes = max(prec_bytes, int(getattr(M, "memory_bytes", 0) or 0))
        except (StackedNewtonError, ValueError, np.linalg.LinAlgError) as exc:
            raise StackedNewtonError(f"Preconditioner failed at Newton iteration {it + 1}: {exc}",
                                     build_result(x, f, False, steps, "preconditioner_failure")) from exc
        count = [0]
        linear_start = time.perf_counter()
        last_update = [linear_start]

        def callback(_):
            count[0] += 1
            now = time.perf_counter()
            if progress is not None and now - last_update[0] >= 10.0:
                progress({"phase": "linear_solve", "newton_iteration": it + 1,
                          "krylov_outer_iteration": count[0], "seconds": now - linear_start,
                          "nonlinear_residual": res})
                last_update[0] = now

        try:
            product = problem.jvp(x)

            def matvec(v, product=product):
                out = product(v)
                if not np.isfinite(out).all():
                    raise StackedNewtonError("Nonfinite Jacobian-vector product")
                return out

            operator = spla.LinearOperator((N, N), matvec=matvec, dtype=float)
            d, info, true_res = preconditioned_lgmres(
                operator, -f, M, side=side, method=krylov_method, rtol=eta, atol=0.0,
                inner_m=inner_m, outer_k=outer_k, maxiter=krylov_maxiter, callback=callback)
        except _LINEAR_ERRORS as exc:
            history.append({"newton_iteration": it + 1, "residual_before": res,
                            "krylov_outer_iterations": int(count[0]), "linear_solve_failed": True,
                            "error": f"{type(exc).__name__}: {exc}",
                            "seconds_linear": time.perf_counter() - linear_start,
                            "active_set_changed": active_changed,
                            "active_count": len(current_active_set)})
            raise StackedNewtonError(
                f"Linear solve failed at Newton iteration {it + 1} (residual {res:.3g}): "
                f"{type(exc).__name__}: {exc}",
                build_result(x, f, False, steps, "linear_solve_failure")) from exc
        record: dict[str, Any] = {
            "newton_iteration": it + 1, "residual_before": res,
            "krylov_outer_iterations": int(count[0]), "krylov_status": int(info),
            "true_linear_residual": true_res, "requested_tolerance": eta * rhs_norm,
            "rhs_norm": rhs_norm, "direction_norm": _norm_inf(d) if np.isfinite(d).all() else float("inf"),
            "seconds_linear": time.perf_counter() - linear_start,
            "active_set_changed": active_changed,
            "active_count": len(current_active_set),
        }
        if not np.isfinite(d).all():
            history.append(record)
            raise StackedNewtonError(
                f"Nonfinite Newton direction at residual {res:.3g}; Krylov status {info}.",
                build_result(x, f, False, steps, "nonfinite_direction"))
        step_norm = _norm_inf(d)
        if kkt_blocked is not None and step_norm <= (
            step_tol if step_tol is not None else max(tol, 1e-10)
        ) * y_scale:
            record.update(
                {
                    "step": 0.0,
                    "backtracks": 0,
                    "residual": res,
                    "kkt_residual": float(kkt_blocked["kkt_residual"]),
                }
            )
            history.append(record)
            raise StackedNewtonError(
                f"Smoothed/Fischer-Burmeister residual {res:.3e} met tolerance "
                f"{tol * jac_scale:.3e}, but exact physical KKT complementarity audit failed "
                f"(kkt_residual={kkt_blocked['kkt_residual']:.3e}).",
                build_result(x, f, False, steps, "kkt_audit_failure", kkt_info=kkt_blocked),
            )
        if small_res and step_tol is not None and step_norm <= step_tol * y_scale:
            record.update({"step": 0.0, "backtracks": 0, "residual": res, "convergence_check": True})
            history.append(record)
            converged, converged_by = True, "residual_and_step"
            break
        if it == max_iter:
            history.append(record)
            break
        # Bound the move in path units (scaled by max(1, |Y|_inf)); never clip the path.
        if max_log_move is None:
            step = dampening
        else:
            bound = max_log_move * y_scale
            step = min(dampening, bound / max(bound, step_norm))
        merit = float(f @ f)
        accepted = False
        backtracks = 0
        for backtracks in range(max_backtracks + 1):
            if backtracks:
                step *= 0.5          # halve only when another trial follows
            candidate = x + step * d
            try:
                fc = problem.residual(candidate)
                if line_search:
                    accepted = float(fc @ fc) <= merit * (1.0 - _ARMIJO_C * step)
                else:
                    accepted = True
            except (StackedNewtonError,) + _TRIAL_ERRORS:
                accepted = False
            if accepted or not line_search:
                break
        if not accepted:
            record.update({"step": step, "backtracks": backtracks, "line_search_failed": True})
            history.append(record)
            if kkt_blocked is not None:
                raise StackedNewtonError(
                    f"Smoothed/Fischer-Burmeister residual {res:.3e} met tolerance "
                    f"{tol * jac_scale:.3e}, but exact physical KKT complementarity audit failed "
                    f"(kkt_residual={kkt_blocked['kkt_residual']:.3e}).",
                    build_result(x, f, False, steps, "kkt_audit_failure", kkt_info=kkt_blocked),
                )
            if small_res and step_tol is not None:
                raise StackedNewtonError(
                    _step_test_message(res, tol * jac_scale, step_norm, step_tol * y_scale,
                                       "the line search along it failed"),
                    build_result(x, f, False, steps, "step_test_failure"))
            raise StackedNewtonError(
                f"Newton line search failed at residual {res:.3g}; Krylov status {info} "
                f"(true linear residual {true_res:.3g}, requested {eta * rhs_norm:.3g}).",
                build_result(x, f, False, steps, "line_search_failure"))
        record.update({"step": step, "backtracks": backtracks, "residual": _norm_inf(fc),
                       "seconds": time.perf_counter() - tic})
        history.append(record)
        if progress is not None:
            progress(dict(record))
        x, f = candidate, fc
        steps = it + 1
        if checkpoint is not None:
            checkpoint(x.copy(), dict(record))

    if not converged:
        if problem.has_mcp and _norm_inf(f) <= tol * jac_scale:
            kkt_fail = problem.audit_mcp_kkt(x)
            if kkt_fail["kkt_residual"] > tol * jac_scale:
                raise StackedNewtonError(
                    f"Smoothed/Fischer-Burmeister residual {_norm_inf(f):.3e} met tolerance "
                    f"{tol * jac_scale:.3e}, but exact physical KKT complementarity audit failed "
                    f"(kkt_residual={kkt_fail['kkt_residual']:.3e}, "
                    f"primal={kkt_fail['primal_bound_violation']:.3e}, "
                    f"dual={kkt_fail['dual_sign_violation']:.3e}, "
                    f"complementarity={kkt_fail['natural_complementarity_residual']:.3e}).",
                    build_result(x, f, False, steps, "kkt_audit_failure", kkt_info=kkt_fail),
                )
        if small_res and step_tol is not None:
            raise StackedNewtonError(
                _step_test_message(_norm_inf(f), tol * jac_scale, step_norm, step_tol * y_scale,
                                   f"the iteration limit ({max_iter}) was reached"),
                build_result(x, f, False, steps, "step_test_failure"))
        raise StackedNewtonError(
            f"Newton iteration limit: residual {_norm_inf(f):.6g}, tolerance {tol:.3g} "
            f"(scaled by {jac_scale:.3g}) after {steps} accepted steps.",
            build_result(x, f, False, steps, "iteration_limit"))
    kkt_final: dict[str, Any] | None = None
    if problem.has_mcp:
        kkt_final = problem.audit_mcp_kkt(x)
        if kkt_final["kkt_residual"] > tol * jac_scale:
            raise StackedNewtonError(
                f"Exact physical KKT complementarity audit failed at termination "
                f"(FB residual {_norm_inf(f):.3e}, exact KKT residual {kkt_final['kkt_residual']:.3e} > "
                f"{tol * jac_scale:.3e}).",
                build_result(x, f, False, steps, "kkt_audit_failure", kkt_info=kkt_final),
            )
    return build_result(x, f, True, steps, converged_by, kkt_info=kkt_final)


def simulate_stacked_surprise_shocks(
    problem_or_equations: StackedProblem | Callable,
    surprise_shocks: Any = None,
    *,
    horizon: int = 100,
    y_init: Any = None,
    y_end: Any = None,
    baseline_shocks: Any = None,
    variable_names: Sequence[str] | None = None,
    mcp: bool = False,
    mcp_bounds: Mapping[str | int, tuple[float | None, float | None]] | None = None,
    mcp_equations: Mapping[str | int, int | tuple[int, float]] | None = None,
    block_format: str = "auto",
    **solver_kwargs: Any,
) -> StackedNewtonResult:
    """Solve a rolling sequence of unanticipated surprise shocks (MIT shocks) via stacked Newton-Krylov."""
    H = _check_positive_int(horizon, "horizon")
    if isinstance(problem_or_equations, StackedProblem):
        base_prob = problem_or_equations
        if mcp or mcp_bounds is not None or mcp_equations is not None:
            base_prob = base_prob.with_mcp(mcp=mcp, mcp_bounds=mcp_bounds, mcp_equations=mcp_equations)
        eq_fn = base_prob._equations
        y0_init = np.array(base_prob.y_init if y_init is None else y_init, dtype=float).ravel()
        yT_end = np.array(base_prob.y_end if y_end is None else y_end, dtype=float).ravel()
        v_names = base_prob.variable_names if variable_names is None else tuple(str(v) for v in variable_names)
        raw_surprise = base_prob.exogenous_path if surprise_shocks is None else surprise_shocks
        jvp_fn = base_prob._jvp_fn
        blocks_fn = base_prob._blocks_fn
        sparse_blocks_fn = base_prob._sparse_blocks_fn
        jvp_method = base_prob._fd_rule
        fd_step = base_prob._fd_step
        terminal_policy = base_prob._terminal_policy
        terminal_jacobian = base_prob._terminal_jacobian
        mcp_specs = base_prob._mcp_specs
        mcp_smoothing = base_prob._mcp_smoothing
        eff_block_fmt = base_prob.block_format if block_format == "auto" else block_format
        sparsity_pattern = base_prob._sparsity_pattern
    else:
        if not callable(problem_or_equations):
            raise TypeError("problem_or_equations must be a StackedProblem or callable equations_fn")
        if surprise_shocks is None or y_init is None or y_end is None:
            raise ValueError("surprise_shocks, y_init and y_end are required when passing equations_fn")
        eq_fn = problem_or_equations
        y0_init = np.asarray(y_init, dtype=float).ravel()
        yT_end = np.asarray(y_end, dtype=float).ravel()
        v_names = (
            tuple(str(v) for v in variable_names)
            if variable_names is not None
            else tuple(f"y_{i}" for i in range(y0_init.size))
        )
        raw_surprise = surprise_shocks
        jvp_fn = None
        blocks_fn = None
        sparse_blocks_fn = None
        jvp_method = "central"
        fd_step = 1e-7
        terminal_policy = None
        terminal_jacobian = None
        mcp_specs = ()
        mcp_smoothing = 0.0
        eff_block_fmt = block_format
        sparsity_pattern = None

    s_arr = np.asarray(raw_surprise, dtype=float)
    exo_is_1d = s_arr.ndim == 1
    s_2d = s_arr.reshape(-1, 1) if exo_is_1d else s_arr
    T_surprise, n_shocks = s_2d.shape
    if baseline_shocks is not None:
        b_arr = np.asarray(baseline_shocks, dtype=float)
        if b_arr.ndim == 1 and n_shocks == 1:
            b_arr = b_arr.reshape(-1, 1)
        if b_arr.shape[0] < H:
            pad = np.repeat(b_arr[-1:, :], H - b_arr.shape[0], axis=0)
            base_exo_2d = np.vstack([b_arr, pad])
        else:
            base_exo_2d = b_arr[:H].copy()
    else:
        base_exo_2d = np.zeros((H, n_shocks), dtype=float)

    n_vars = y0_init.size
    current_state = y0_init.copy()
    realized_path = np.zeros((T_surprise, n_vars), dtype=float)
    total_iters = 0
    max_res = 0.0
    initial_res_max = 0.0
    max_comp_prod = 0.0
    max_mcp_feas = 0.0
    max_kkt_res = 0.0
    all_binding: dict[str, list[int]] = {}
    rolling_history: list[Mapping[str, Any]] = []
    rolling_meta: list[dict[str, Any]] = []
    last_prec = "none"
    t0 = time.perf_counter()

    for t in range(T_surprise):
        exo_t_2d = base_exo_2d.copy()
        exo_t_2d[0, :] = s_2d[t, :]
        exo_t = exo_t_2d.ravel() if exo_is_1d else exo_t_2d
        prob_t = StackedProblem(
            eq_fn,
            current_state,
            yT_end,
            exo_t,
            n_periods=H,
            jvp_fn=jvp_fn,
            blocks_fn=blocks_fn,
            sparse_blocks_fn=sparse_blocks_fn,
            jvp_method=jvp_method,
            variable_names=v_names,
            fd_step=fd_step,
            terminal_policy=terminal_policy,
            terminal_jacobian=terminal_jacobian,
            mcp=mcp if not mcp_specs else False,
            mcp_bounds=mcp_bounds if not mcp_specs else None,
            mcp_equations=mcp_equations if not mcp_specs else None,
            mcp_smoothing=mcp_smoothing,
            mcp_specs=mcp_specs if mcp_specs else None,
            block_format=eff_block_fmt,
            sparsity_pattern=sparsity_pattern,
        )
        res_t = solve_stacked_newton_krylov(prob_t, **solver_kwargs)
        current_state = res_t.path.iloc[0].to_numpy(dtype=float, copy=True)
        realized_path[t, :] = current_state
        total_iters += res_t.iterations
        max_res = max(max_res, res_t.residual_norm)
        initial_res_max = max(initial_res_max, res_t.initial_residual_norm)
        last_prec = res_t.preconditioner
        rolling_history.extend(res_t.linear_history)
        rolling_meta.append(dict(res_t.metadata))
        if prob_t.has_mcp:
            bp = res_t.metadata.get("binding_periods") or {}
            for k_name, periods_list in bp.items():
                all_binding.setdefault(k_name, [])
                if 1 in periods_list:
                    all_binding[k_name].append(t + 1)
            max_comp_prod = max(max_comp_prod, float(res_t.metadata.get("complementarity_residual", 0.0)))
            max_mcp_feas = max(max_mcp_feas, float(res_t.metadata.get("physical_mcp_feasibility", 0.0)))
            max_kkt_res = max(max_kkt_res, float(res_t.metadata.get("physical_kkt_residual", 0.0)))

    Y_out = _readonly(realized_path)
    path_df = pd.DataFrame(Y_out, index=pd.RangeIndex(1, T_surprise + 1, name="t"), columns=list(v_names), copy=False)
    has_any_mcp = bool(mcp or mcp_bounds or mcp_specs)
    meta_out: dict[str, Any] = {
        "mode": "surprise",
        "horizon": H,
        "n_periods": T_surprise,
        "n_vars": n_vars,
        "y_init": _readonly(y0_init),
        "y_end": _readonly(yT_end),
        "exogenous_path": _readonly(s_arr),
        "has_mcp": has_any_mcp,
        "has_terminal_policy": terminal_policy is not None,
        "seconds": time.perf_counter() - t0,
        "rolling_solves": tuple(rolling_meta),
        "converged_by": "surprise_sequence",
    }
    if has_any_mcp:
        meta_out["binding_periods"] = all_binding
        meta_out["complementarity_residual"] = max_comp_prod
        meta_out["physical_mcp_feasibility"] = max_mcp_feas
        meta_out["physical_kkt_residual"] = max_kkt_res
        meta_out["kkt_audit"] = {
            "kkt_residual": max_kkt_res,
            "mcp_feasibility": max_mcp_feas,
            "complementarity_product": max_comp_prod,
            "binding_periods": all_binding,
        }
    return StackedNewtonResult(
        path=path_df,
        converged=True,
        iterations=int(total_iters),
        residual_norm=float(max_res),
        initial_residual_norm=float(initial_res_max),
        terminal_error=float(_norm_inf(Y_out[-1] - yT_end)),
        linear_history=tuple(rolling_history),
        preconditioner=last_prec,
        variable_names=tuple(v_names),
        metadata=meta_out,
    )


# ---------------------------------------------------------------------------
# Horizon comparison
# ---------------------------------------------------------------------------
def _trajectory(obj: Any, label: str) -> dict[str, Any]:
    """Extract path, names, convergence and boundary information from a result-like object."""
    info: dict[str, Any] = {"converged": None, "y_init": None, "y_end": None, "exo": None}
    if isinstance(obj, StackedNewtonResult):
        info["path"] = obj.to_numpy()
        info["names"] = tuple(obj.variable_names) or tuple(map(str, obj.path.columns))
        info["converged"] = bool(obj.converged)
        info["y_init"] = obj.metadata.get("y_init")
        info["y_end"] = obj.metadata.get("y_end")
        info["exo"] = obj.metadata.get("exogenous_path")
    elif isinstance(obj, pd.DataFrame):
        info["path"] = obj.to_numpy(dtype=float)
        info["names"] = tuple(map(str, obj.columns))
    elif hasattr(obj, "path") and isinstance(getattr(obj, "path"), pd.DataFrame):
        info["path"] = obj.path.to_numpy(dtype=float)
        info["names"] = tuple(getattr(obj, "variable_names", ()) or map(str, obj.path.columns))
        if hasattr(obj, "converged"):
            info["converged"] = bool(obj.converged)
    else:
        arr = np.asarray(obj, dtype=float)
        if arr.ndim != 2:
            raise ValueError(f"{label} trajectory must be a (T, n_vars) array, DataFrame or result")
        info["path"] = arr
        info["names"] = tuple(f"y_{i}" for i in range(arr.shape[1]))
    path = np.asarray(info["path"], dtype=float)
    if path.ndim != 2 or path.shape[0] < 1:
        raise ValueError(f"{label} trajectory must be a (T, n_vars) array")
    if not np.isfinite(path).all():
        raise ValueError(f"{label} trajectory contains nonfinite values")
    info["path"] = path
    return info


def compare_horizons(short: Any, long: Any, *, periods: int = 20, tolerance: float = 1e-5
                     ) -> HorizonComparison:
    """Horizon-doubling acceptance: compare the first ``periods`` dates of two solves.

    ``short`` and ``long`` are :class:`StackedNewtonResult` objects (preferred),
    :class:`PerfectForesightResult` objects, DataFrames or ``(T, n_vars)`` arrays.
    The long trajectory must be strictly longer, both must have the same number
    of variables, and results that carry a ``converged`` flag must be converged
    (an unaccepted trajectory raises :class:`StackedNewtonError`). When both
    results record their boundaries and exogenous paths, the boundaries must agree
    to 1e-9 and the long exogenous path must equal the short one on the shared
    dates and hold its last row afterwards (the same announced policy, held
    beyond the short horizon).

    The statistic is ``max_{t <= periods} |y^short_t - y^long_t|`` (recorded as the
    ``state_gap`` criterion, default tolerance 1e-5). Passing it at one horizon
    pair is evidence of horizon stability of the retained variables over the
    window only; it is not a certificate for the infinite-horizon problem.
    """
    tolerance = float(tolerance)
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("Horizon tolerance must be finite and positive.")
    a = _trajectory(short, "short")
    b = _trajectory(long, "long")
    Ts, Tl = a["path"].shape[0], b["path"].shape[0]
    periods = int(periods)
    if periods < 1 or periods > min(Ts, Tl):
        raise ValueError("Comparison periods must lie within both trajectories.")
    if Tl <= Ts:
        raise ValueError("Second solution must have a longer horizon.")
    if a["path"].shape[1] != b["path"].shape[1]:
        raise ValueError("Horizon trajectories must have the same state dimensions.")
    if a["converged"] is False or b["converged"] is False:
        raise StackedNewtonError("Cannot compare unaccepted trajectories.")
    for name in ("y_init", "y_end"):
        first, second = a[name], b[name]
        if first is not None and second is not None:
            if np.shape(first) != np.shape(second) or not np.allclose(first, second, rtol=0.0, atol=1e-9):
                raise ValueError(f"Horizon comparisons require identical {name} boundaries.")
    if a["exo"] is not None and b["exo"] is not None:
        es = np.asarray(a["exo"], dtype=float).reshape(Ts, -1)
        el = np.asarray(b["exo"], dtype=float).reshape(Tl, -1)
        held = np.broadcast_to(es[-1], (Tl - Ts, es.shape[1]))
        if (es.shape[1] != el.shape[1] or not np.allclose(el[:Ts], es, rtol=0.0, atol=1e-12)
                or not np.allclose(el[Ts:], held, rtol=0.0, atol=1e-12)):
            raise ValueError("Horizon comparisons require the same exogenous path, held beyond the short horizon.")
    diff = np.abs(a["path"][:periods] - b["path"][:periods])
    per_variable = diff.max(axis=0)
    error = float(per_variable.max(initial=0.0))
    names = tuple(a["names"]) if len(a["names"]) == diff.shape[1] else tuple(f"y_{i}" for i in range(diff.shape[1]))
    t_idx, v_idx = np.unravel_index(int(np.argmax(diff)), diff.shape)
    return HorizonComparison(
        periods=periods, short_horizon=int(Ts), long_horizon=int(Tl), max_abs_difference=error,
        tolerance=tolerance, passed=bool(error <= tolerance), variable_names=names,
        variable_differences=tuple(float(v) for v in per_variable),
        worst_variable=names[v_idx], worst_period=int(t_idx) + 1,
        metadata={"criterion": "state_gap", "norm": "max over variables and the first `periods` dates"})


compare_stacked_horizons = compare_horizons
