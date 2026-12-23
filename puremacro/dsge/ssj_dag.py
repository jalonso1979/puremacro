r"""Generalized Directed Acyclic Graph (DAG) Sequence-Space Jacobians for HANK & DSGE.

Implements the Auclert, Bardóczy, Rognlie & Straub (2021, *Econometrica*)
Sequence-Space Jacobian (SSJ) block-DAG compiler and general-equilibrium
solver in pure NumPy/SciPy:

1. `SimpleBlock`:
   Maps input sequences (with arbitrary lags/leads $x_{t+k}$) to output sequences.
   Automatically differentiates the block at the steady state using
   `puremacro._autodiff.DualArray` to assemble exact $(T \times T)$ Toeplitz
   sequence-space Jacobians without manual derivative formulas.

2. `HetBlock`:
   Wraps heterogeneous-agent Fake-News Sequence-Space Jacobians
   ($\mathcal{J}^{Y, X} \in \mathbb{R}^{T \times T}$) from `dp_sequence_jacobian`,
   1-asset/2-asset EGM, or continuous-time Achdou HJB solvers, together with an
   optional nonlinear transition evaluator.

3. `SolvedBlock`:
   Resolves an implicit sub-block $h(u, x) = 0$ via $\mathcal{J}^{u, x} = -H_u^{-1} H_x$.

4. `BlockDAG`:
   Topologically orders blocks, propagates total Jacobians via the sequence-space
   chain rule
   $$\mathcal{J}^{Y, Z} = \sum_{X} \mathcal{J}^{Y, X} \mathcal{J}^{X, Z},$$
   resolves general-equilibrium unknowns via $G_U = -H_U^{-1} H_Z$, extracts
   Wold moving-average matrices $\{M_s\}_{s=0}^{T-1}$ for Whittle likelihood and
   IRF matching, and solves full nonlinear transitions via preconditioned
   quasi-Newton iteration around $H_U^{-1}$.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

if TYPE_CHECKING:
    import matplotlib.figure

import numpy as np
import pandas as pd
import scipy.linalg

from puremacro._autodiff import DualArray, seed_dual_vector
from puremacro.reports import _df_to_latex, _df_to_markdown, _df_to_typst

__all__ = [
    "SimpleBlock",
    "HetBlock",
    "SolvedBlock",
    "BlockDAG",
    "SSJDAGResult",
]


def _shift_series(series: np.ndarray, lead: int, ss_val: float) -> np.ndarray:
    """Shift a 1D path of length `T` by `lead` periods (lead > 0 forward, lead < 0 lag)."""
    T = len(series)
    if lead == 0:
        return series
    out = np.empty(T, dtype=np.float64)
    if lead > 0:
        if lead >= T:
            out.fill(ss_val)
        else:
            out[: T - lead] = series[lead:]
            out[T - lead :] = ss_val
    else:
        lag = -lead
        if lag >= T:
            out.fill(ss_val)
        else:
            out[:lag] = ss_val
            out[lag:] = series[: T - lag]
    return out


def _toeplitz_shift_matrix(T: int, lead: int, weight: float) -> np.ndarray:
    """Return `weight * S_lead` of shape `(T, T)` where `(S_lead @ dx)_t = dx_{t + lead}`."""
    mat = np.zeros((T, T), dtype=np.float64)
    if abs(lead) >= T or weight == 0.0:
        return mat
    if lead == 0:
        np.fill_diagonal(mat, weight)
    elif lead > 0:
        idx = np.arange(T - lead)
        mat[idx, idx + lead] = weight
    else:
        lag = -lead
        idx = np.arange(lag, T)
        mat[idx, idx - lag] = weight
    return mat


class _SecantInverse:
    """The inverse of a steady-state Jacobian, corrected by the changes seen along an iteration.

    Far from the steady state the fixed Jacobian converges slowly or cycles.
    Broyden's (good) rank-one update needs no further derivative and keeps the
    steady-state factorization.
    """

    def __init__(self, jacobian: np.ndarray) -> None:
        self._factor = scipy.linalg.lu_factor(jacobian)
        self._updates: list[tuple[np.ndarray, np.ndarray]] = []

    def apply(self, vector: np.ndarray) -> np.ndarray:
        out = scipy.linalg.lu_solve(self._factor, vector)
        for left, right in self._updates:
            out = out + left * float(right @ out)
        return out

    def update(self, step: np.ndarray, change: np.ndarray) -> None:
        """Make the inverse map the observed ``change`` in the residual to ``step``."""
        image = self.apply(change)
        scale = float(step @ image)
        if abs(scale) > 1e-10 * float(np.linalg.norm(step) * np.linalg.norm(image)):
            self._updates.append(((step - image) / scale, step.copy()))

    def reset(self) -> bool:
        """Return to the steady-state Jacobian; False when nothing had been changed."""
        changed = bool(self._updates)
        self._updates.clear()
        return changed


def _descend(
    residual: Callable[[np.ndarray], tuple[np.ndarray, Any]],
    point: np.ndarray,
    gap: np.ndarray,
    extra: Any,
    inverse: _SecantInverse,
    tolerance: Callable[[np.ndarray], float],
    max_iter: int,
) -> tuple[np.ndarray, np.ndarray, Any, int]:
    """Quasi-Newton steps with halving until the largest residual is within ``tolerance``.

    A trial point at which the residual cannot be evaluated counts as a step that
    is too long. Returns the last point accepted, its residual, whatever else
    ``residual`` returned there, and the number of iterations.
    """
    norm, iterations = float(np.max(np.abs(gap))), 0
    while norm > tolerance(point) and iterations < max_iter:
        iterations += 1
        direction, step, accepted = -inverse.apply(gap), 1.0, False
        while step >= 1e-6:
            trial = point + step * direction
            try:
                with np.errstate(all="ignore"):
                    trial_gap, trial_extra = residual(trial)
                trial_norm = float(np.max(np.abs(trial_gap)))
            except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError):
                trial_norm = float("nan")
            if np.isfinite(trial_norm) and trial_norm < norm:
                inverse.update(trial - point, trial_gap - gap)
                point, gap, extra, norm, accepted = trial, trial_gap, trial_extra, trial_norm, True
                break
            step *= 0.5
        if not accepted and not inverse.reset():
            break
    return point, gap, extra, iterations


def _feasible_start(
    residual: Callable[[np.ndarray], tuple[np.ndarray, Any]],
    guess: np.ndarray,
    rest: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, Any]:
    """The first point from ``guess`` towards ``rest`` at which ``residual`` can be evaluated.

    The linear prediction of a large shock can leave the domain of a block, for
    example with a negative argument of a root, although the model has a solution.
    """
    error: Exception | None = None
    for share in (*0.5 ** np.arange(12), 0.0):
        point = rest + share * (guess - rest)
        try:
            with np.errstate(all="ignore"):
                gap, extra = residual(point)
        except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            error = error or exc
            continue
        if np.isfinite(gap).all():
            return point, gap, extra
    if error is not None:
        raise error
    raise RuntimeError("The equations have no finite value at the linear prediction, at the steady state of the "
                       "unknowns, or in between: the shock may be too large for this model")


class _ShiftedVarProxy:
    """Callable variable handle inside `SimpleBlock` supporting `x(0)`, `x(-1)`, `x(+1)`."""

    def __init__(self, base: Any, shift_resolver: Callable[[int], Any]) -> None:
        self._base = base
        self._shift_resolver = shift_resolver

    def __call__(self, lead: int = 0) -> Any:
        return self._shift_resolver(int(lead))

    def __getattr__(self, item: str) -> Any:
        return getattr(self._base, item)

    def _binary(self, other: Any, op: Callable[[Any, Any], Any]) -> Any:
        other_val = other._base if isinstance(other, _ShiftedVarProxy) else other
        return op(self._base, other_val)

    def __add__(self, other: Any) -> Any:
        return self._binary(other, lambda a, b: a + b)

    def __radd__(self, other: Any) -> Any:
        return self._binary(other, lambda a, b: b + a)

    def __sub__(self, other: Any) -> Any:
        return self._binary(other, lambda a, b: a - b)

    def __rsub__(self, other: Any) -> Any:
        return self._binary(other, lambda a, b: b - a)

    def __mul__(self, other: Any) -> Any:
        return self._binary(other, lambda a, b: a * b)

    def __rmul__(self, other: Any) -> Any:
        return self._binary(other, lambda a, b: b * a)

    def __truediv__(self, other: Any) -> Any:
        return self._binary(other, lambda a, b: a / b)

    def __rtruediv__(self, other: Any) -> Any:
        return self._binary(other, lambda a, b: b / a)

    def __pow__(self, other: Any) -> Any:
        return self._binary(other, lambda a, b: a ** b)

    def __rpow__(self, other: Any) -> Any:
        return self._binary(other, lambda a, b: b ** a)

    def __neg__(self) -> Any:
        return -self._base

    def __pos__(self) -> Any:
        return +self._base

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        unwrapped = [inp._base if isinstance(inp, _ShiftedVarProxy) else inp for inp in inputs]
        return getattr(ufunc, method)(*unwrapped, **kwargs)


@dataclass(frozen=True)
class SimpleBlock:
    """Analytical sequence-space block with automatic `DualArray` Toeplitz differentiation.

    Parameters
    ----------
    name : str
        Block identifier.
    inputs : Sequence[str]
        Input variable names consumed by `fn`.
    outputs : Sequence[str]
        Output variable names returned by `fn`.
    fn : Callable[[Mapping[str, Any], Mapping[str, float]], Mapping[str, Any]]
        Function `(vars_dict, params_dict) -> outputs_dict`. Inside `fn`, any
        input variable `x = vars_dict["x"]` can be used directly for date `t` or
        called as `x(-1)` / `x(+1)` for lags and leads.
    max_lag, max_lead : int, default 2
        Lags and leads seeded in the first differentiation pass. They do not
        limit the block: when `fn` asks for a longer shift, the pass is repeated
        with a window that contains it, so every shift enters the Jacobian.
    """

    name: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    fn: Callable[[Mapping[str, Any], Mapping[str, float]], Mapping[str, Any]]
    max_lag: int = 2
    max_lead: int = 2

    def __init__(
        self,
        name: str,
        inputs: Sequence[str],
        outputs: Sequence[str],
        fn: Callable[[Mapping[str, Any], Mapping[str, float]], Mapping[str, Any]],
        *,
        max_lag: int = 2,
        max_lead: int = 2,
    ) -> None:
        object.__setattr__(self, "name", str(name))
        object.__setattr__(self, "inputs", tuple(str(x) for x in inputs))
        object.__setattr__(self, "outputs", tuple(str(y) for y in outputs))
        object.__setattr__(self, "fn", fn)
        object.__setattr__(self, "max_lag", int(max_lag))
        object.__setattr__(self, "max_lead", int(max_lead))

    def _differentiate(
        self,
        steady_state: Mapping[str, float],
        params: Mapping[str, float],
        shifts: list[int],
    ) -> tuple[Mapping[str, Any], set[int]]:
        """Evaluate `fn` on dual numbers seeded at `shifts`; also return the shifts it used."""
        n_shifts = len(shifts)
        dual_vec = seed_dual_vector(np.array(
            [float(steady_state[inp]) for inp in self.inputs for _ in shifts], dtype=np.float64))
        requested = {0}

        def _make_resolver(offset: int, ss_v: float) -> Callable[[int], Any]:
            def _resolve(lead: int) -> Any:
                requested.add(lead)
                # A shift outside the window has no seed yet; the caller widens it.
                return dual_vec[offset + shifts.index(lead)] if lead in shifts else ss_v

            return _resolve

        proxies: dict[str, Any] = {}
        for i, inp in enumerate(self.inputs):
            offset = i * n_shifts
            proxies[inp] = _ShiftedVarProxy(
                dual_vec[offset + shifts.index(0)], _make_resolver(offset, float(steady_state[inp])))
        return self.fn(proxies, params), requested

    def jacobian(
        self,
        steady_state: Mapping[str, float],
        params: Mapping[str, float],
        T: int,
    ) -> dict[str, dict[str, np.ndarray]]:
        """Assemble exact `(T, T)` Toeplitz sequence-space Jacobians via `DualArray`."""
        first, last = -max(self.max_lag, 0), max(self.max_lead, 0)
        while True:
            shifts = list(range(first, last + 1))
            raw_out, requested = self._differentiate(steady_state, params, shifts)
            if min(requested) >= first and max(requested) <= last:
                break
            first, last = min(first, *requested), max(last, *requested)
        n_shifts = len(shifts)
        P = len(self.inputs) * n_shifts
        jac_out: dict[str, dict[str, np.ndarray]] = {out: {} for out in self.outputs}

        for out_name in self.outputs:
            val_obj = raw_out[out_name]
            if isinstance(val_obj, _ShiftedVarProxy):
                val_obj = val_obj._base
            if isinstance(val_obj, DualArray):
                ders = np.asarray(val_obj.der, dtype=np.float64).reshape(P)
            else:
                ders = np.zeros(P, dtype=np.float64)

            for i, inp in enumerate(self.inputs):
                mat = np.zeros((T, T), dtype=np.float64)
                offset = i * n_shifts
                for s_idx, lead in enumerate(shifts):
                    w = float(ders[offset + s_idx])
                    if w != 0.0:
                        mat += _toeplitz_shift_matrix(T, lead, w)
                jac_out[out_name][inp] = mat

        return jac_out

    def evaluate(
        self,
        paths: Mapping[str, np.ndarray],
        steady_state: Mapping[str, float],
        params: Mapping[str, float],
        T: int,
    ) -> dict[str, np.ndarray]:
        """Evaluate the nonlinear block along time paths of length `T`."""
        var_proxies: dict[str, Any] = {}
        for inp in self.inputs:
            series = np.asarray(
                paths.get(inp, np.full(T, float(steady_state[inp]), dtype=np.float64)),
                dtype=np.float64,
            )
            ss_v = float(steady_state[inp])

            def _make_path_resolver(ser: np.ndarray, sv: float):
                def _resolve(lead: int) -> np.ndarray:
                    return _shift_series(ser, int(lead), sv)

                return _resolve

            var_proxies[inp] = _ShiftedVarProxy(series, _make_path_resolver(series, ss_v))

        raw_out = self.fn(var_proxies, params)
        out_paths: dict[str, np.ndarray] = {}
        for out_name in self.outputs:
            v = raw_out[out_name]
            if isinstance(v, _ShiftedVarProxy):
                v = v._base
            arr = np.asarray(v, dtype=np.float64)
            if arr.ndim == 0:
                arr = np.full(T, float(arr), dtype=np.float64)
            out_paths[out_name] = arr
        return out_paths


@dataclass(frozen=True)
class HetBlock:
    """Heterogeneous-agent Sequence-Space Jacobian block.

    Parameters
    ----------
    name : str
        Block identifier.
    inputs : Sequence[str]
        Aggregate input names into the household block (e.g. `("r", "w")`).
    outputs : Sequence[str]
        Aggregate output names from the household block (e.g. `("C", "A")`).
    jacobian_fn : Callable[[int], Mapping[str, Mapping[str, np.ndarray]]] | Mapping[str, Mapping[str, np.ndarray]]
        Precomputed nested mapping `{output: {input: J_matrix}}` or callable `fn(T)`
        returning `(T, T)` Fake-News Jacobians.
    nonlinear_fn : Callable[[Mapping[str, np.ndarray], Mapping[str, float], int], Mapping[str, np.ndarray]] | None
        Optional nonlinear transition evaluator. When omitted, evaluates the
        exact first-order sequence-space response around `steady_state`.
    """

    name: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    jacobian_fn: Any
    nonlinear_fn: Callable[[Mapping[str, np.ndarray], Mapping[str, float], int], Mapping[str, np.ndarray]] | None = None

    def __init__(
        self,
        name: str,
        inputs: Sequence[str],
        outputs: Sequence[str],
        jacobian_fn: Any,
        *,
        nonlinear_fn: Callable[[Mapping[str, np.ndarray], Mapping[str, float], int], Mapping[str, np.ndarray]] | None = None,
    ) -> None:
        object.__setattr__(self, "name", str(name))
        object.__setattr__(self, "inputs", tuple(str(x) for x in inputs))
        object.__setattr__(self, "outputs", tuple(str(y) for y in outputs))
        object.__setattr__(self, "jacobian_fn", jacobian_fn)
        object.__setattr__(self, "nonlinear_fn", nonlinear_fn)

    def jacobian(
        self,
        steady_state: Mapping[str, float],
        params: Mapping[str, float],
        T: int,
    ) -> dict[str, dict[str, np.ndarray]]:
        raw = self.jacobian_fn(T) if callable(self.jacobian_fn) else self.jacobian_fn
        out: dict[str, dict[str, np.ndarray]] = {o: {} for o in self.outputs}
        for o in self.outputs:
            for i in self.inputs:
                mat = np.asarray(raw[o][i], dtype=np.float64)
                if mat.shape != (T, T):
                    raise ValueError(
                        f"HetBlock {self.name!r} Jacobian ({o}, {i}) has shape {mat.shape}, expected ({T}, {T})"
                    )
                out[o][i] = mat
        return out

    def evaluate(
        self,
        paths: Mapping[str, np.ndarray],
        steady_state: Mapping[str, float],
        params: Mapping[str, float],
        T: int,
    ) -> dict[str, np.ndarray]:
        if self.nonlinear_fn is not None:
            return dict(self.nonlinear_fn(paths, steady_state, T))
        jacs = self.jacobian(steady_state, params, T)
        out_paths: dict[str, np.ndarray] = {}
        for o in self.outputs:
            y_path = np.full(T, float(steady_state[o]), dtype=np.float64)
            for i in self.inputs:
                dx = np.asarray(paths[i], dtype=np.float64) - float(steady_state[i])
                y_path = y_path + jacs[o][i] @ dx
            out_paths[o] = y_path
        return out_paths


@dataclass(frozen=True)
class SolvedBlock:
    """Implicit sequence-space block resolving local unknowns $u$ from residuals $h(u, x) = 0$."""

    name: str
    unknowns: tuple[str, ...]
    targets: tuple[str, ...]
    inner_block: SimpleBlock

    def __init__(
        self,
        name: str,
        unknowns: Sequence[str],
        targets: Sequence[str],
        inner_block: SimpleBlock,
    ) -> None:
        u_tup = tuple(str(u) for u in unknowns)
        t_tup = tuple(str(t) for t in targets)
        if len(u_tup) != len(t_tup):
            raise ValueError("SolvedBlock requires equal numbers of unknowns and targets")
        object.__setattr__(self, "name", str(name))
        object.__setattr__(self, "unknowns", u_tup)
        object.__setattr__(self, "targets", t_tup)
        object.__setattr__(self, "inner_block", inner_block)

    @property
    def inputs(self) -> tuple[str, ...]:
        return tuple(x for x in self.inner_block.inputs if x not in self.unknowns)

    @property
    def outputs(self) -> tuple[str, ...]:
        return self.unknowns

    def jacobian(
        self,
        steady_state: Mapping[str, float],
        params: Mapping[str, float],
        T: int,
    ) -> dict[str, dict[str, np.ndarray]]:
        inner_J = self.inner_block.jacobian(steady_state, params, T)
        n_u = len(self.unknowns)
        H_u = np.zeros((n_u * T, n_u * T), dtype=np.float64)
        for r, t_name in enumerate(self.targets):
            for c, u_name in enumerate(self.unknowns):
                H_u[r * T : (r + 1) * T, c * T : (c + 1) * T] = inner_J[t_name][u_name]

        lu, piv = scipy.linalg.lu_factor(H_u)
        out: dict[str, dict[str, np.ndarray]] = {u: {} for u in self.unknowns}
        for inp in self.inputs:
            H_x = np.zeros((n_u * T, T), dtype=np.float64)
            for r, t_name in enumerate(self.targets):
                H_x[r * T : (r + 1) * T, :] = inner_J[t_name][inp]
            G_x = -scipy.linalg.lu_solve((lu, piv), H_x)
            for c, u_name in enumerate(self.unknowns):
                out[u_name][inp] = G_x[c * T : (c + 1) * T, :]
        return out

    def evaluate(
        self,
        paths: Mapping[str, np.ndarray],
        steady_state: Mapping[str, float],
        params: Mapping[str, float],
        T: int,
    ) -> dict[str, np.ndarray]:
        """Solve the nonlinear block for its unknowns along the given input paths.

        Quasi-Newton iteration from the unknowns in `paths` (their steady state
        when absent), starting with the steady-state Jacobian. Raises
        `RuntimeError` when the targets cannot be brought to zero.
        """
        inner_J = self.inner_block.jacobian(steady_state, params, T)
        jacobian = np.block([[inner_J[target][name] for name in self.unknowns] for target in self.targets])
        rest = np.concatenate([np.full(T, float(steady_state[name])) for name in self.unknowns])
        guess = np.concatenate([
            np.asarray(paths.get(name, np.full(T, float(steady_state[name]))), dtype=np.float64)
            for name in self.unknowns])

        def residual(stacked: np.ndarray) -> tuple[np.ndarray, None]:
            current = {**paths, **dict(zip(self.unknowns, np.split(stacked, len(self.unknowns))))}
            values = self.inner_block.evaluate(current, steady_state, params, T)
            return np.concatenate([values[target] for target in self.targets]), None

        point, norm = guess, float("inf")
        for start in (guess, rest):
            point, gap, _ = _feasible_start(residual, start, rest)
            point, gap, _, _ = _descend(residual, point, gap, None, _SecantInverse(jacobian),
                                        lambda u: 1e-13 * max(1.0, float(np.max(np.abs(u)))), 200)
            norm = float(np.max(np.abs(gap)))
            if norm <= 1e-9:
                return dict(zip(self.unknowns, np.split(point, len(self.unknowns))))
        raise RuntimeError(f"SolvedBlock {self.name!r} was not solved along these paths: "
                           f"largest target residual {norm:.3g}")


@dataclass(frozen=True)
class SSJDAGResult:
    """Result container for a solved Sequence-Space Jacobian DAG transition or IRF."""

    paths: pd.DataFrame
    ge_jacobians: dict[str, dict[str, np.ndarray]]
    H_U_condition: float
    residual_norm: float
    iterations: int
    converged: bool
    mode: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> pd.DataFrame:
        rows = [
            {"Metric": "Solver Mode", "Value": self.mode},
            {"Metric": "Horizon T", "Value": str(len(self.paths))},
            {"Metric": "Variables", "Value": ", ".join(self.paths.columns)},
            {"Metric": "Condition Number cond(H_U)", "Value": f"{self.H_U_condition:.4e}"},
            {"Metric": "Max Target Residual ||H||_inf", "Value": f"{self.residual_norm:.4e}"},
            {"Metric": "Iterations", "Value": str(self.iterations)},
            {"Metric": "Converged", "Value": str(self.converged)},
        ]
        return pd.DataFrame(rows).set_index("Metric")

    def to_dataframe(self) -> pd.DataFrame:
        return self.paths.copy()

    def to_markdown(self, **kwargs: Any) -> str:
        return _df_to_markdown(self.paths, **kwargs)

    def to_latex(self, **kwargs: Any) -> str:
        return _df_to_latex(self.paths, **kwargs)

    def to_typst(self, **kwargs: Any) -> str:
        return _df_to_typst(self.paths, **kwargs)

    def plot(
        self,
        variables: Sequence[str] | None = None,
        figsize: tuple[float, float] = (10.0, 4.5),
    ) -> matplotlib.figure.Figure:
        import matplotlib.pyplot as plt

        cols = list(variables) if variables is not None else list(self.paths.columns[:4])
        fig, axes = plt.subplots(1, len(cols), figsize=figsize, constrained_layout=True)
        if len(cols) == 1:
            axes = [axes]
        for ax, col in zip(axes, cols):
            ax.plot(self.paths.index, self.paths[col], lw=2.0)
            ax.axhline(0.0, color="gray", ls="--", lw=0.8)
            ax.set_title(col)
            ax.set_xlabel("Period t")
        return fig


class BlockDAG:
    """Directed Acyclic Graph of sequence-space blocks (`SimpleBlock`, `HetBlock`, `SolvedBlock`).

    Parameters
    ----------
    blocks : Sequence[SimpleBlock | HetBlock | SolvedBlock]
        Blocks in the model (automatically sorted topologically).
    unknowns : Sequence[str]
        Aggregate unknown variable names $U$.
    exogenous : Sequence[str]
        Aggregate exogenous shock names $Z$.
    targets : Sequence[str]
        Target residual output names $H(U, Z) = 0$ (must match `len(unknowns)`).
    """

    def __init__(
        self,
        blocks: Sequence[SimpleBlock | HetBlock | SolvedBlock],
        unknowns: Sequence[str],
        exogenous: Sequence[str],
        targets: Sequence[str],
    ) -> None:
        self.unknowns = tuple(str(u) for u in unknowns)
        self.exogenous = tuple(str(z) for z in exogenous)
        self.targets = tuple(str(t) for t in targets)
        if len(self.unknowns) != len(self.targets):
            raise ValueError(
                f"BlockDAG requires equal numbers of unknowns ({len(self.unknowns)}) and targets ({len(self.targets)})"
            )
        self.blocks = self._topological_sort(list(blocks))

    @staticmethod
    def _topological_sort(
        blocks: list[SimpleBlock | HetBlock | SolvedBlock],
    ) -> tuple[SimpleBlock | HetBlock | SolvedBlock, ...]:
        producer: dict[str, int] = {}
        for idx, blk in enumerate(blocks):
            for out in blk.outputs:
                if out in producer:
                    raise ValueError(f"Duplicate block output variable {out!r}")
                producer[out] = idx

        n = len(blocks)
        deps: dict[int, set[int]] = {i: set() for i in range(n)}
        for i, blk in enumerate(blocks):
            for inp in blk.inputs:
                if inp in producer and producer[inp] != i:
                    deps[i].add(producer[inp])

        ordered: list[SimpleBlock | HetBlock | SolvedBlock] = []
        visited: set[int] = set()
        visiting: set[int] = set()

        def _visit(node: int) -> None:
            if node in visited:
                return
            if node in visiting:
                raise ValueError(f"Cycle detected in BlockDAG involving block {blocks[node].name!r}")
            visiting.add(node)
            for d in sorted(deps[node]):
                _visit(d)
            visiting.remove(node)
            visited.add(node)
            ordered.append(blocks[node])

        for i in range(n):
            _visit(i)
        return tuple(ordered)

    def forward_jacobians(
        self,
        steady_state: Mapping[str, float],
        params: Mapping[str, float],
        T: int,
    ) -> dict[str, dict[str, np.ndarray]]:
        """Accumulate total Jacobians $dY / d(U, Z)$ along the topological DAG."""
        seeds = list(self.unknowns) + list(self.exogenous)
        eye = np.eye(T, dtype=np.float64)
        total_J: dict[str, dict[str, np.ndarray]] = {
            s: {s2: (eye.copy() if s == s2 else np.zeros((T, T), dtype=np.float64)) for s2 in seeds}
            for s in seeds
        }

        for blk in self.blocks:
            blk_J = blk.jacobian(steady_state, params, T)
            for out in blk.outputs:
                total_J[out] = {
                    s: np.zeros((T, T), dtype=np.float64) for s in seeds
                }
                for inp in blk.inputs:
                    J_oi = blk_J[out][inp]
                    if inp in total_J:
                        for s in seeds:
                            J_is = total_J[inp][s]
                            if np.any(J_is != 0.0):
                                total_J[out][s] = total_J[out][s] + J_oi @ J_is

        return total_J

    def ge_jacobians(
        self,
        steady_state: Mapping[str, float],
        params: Mapping[str, float],
        T: int,
    ) -> tuple[dict[str, dict[str, np.ndarray]], np.ndarray, float]:
        """Compute general-equilibrium Sequence-Space Jacobians $G^{Y, Z}$ for all variables $Y$."""
        total_J = self.forward_jacobians(steady_state, params, T)
        n_u = len(self.unknowns)
        n_z = len(self.exogenous)

        H_U = np.zeros((n_u * T, n_u * T), dtype=np.float64)
        H_Z = np.zeros((n_u * T, n_z * T), dtype=np.float64)

        for r, t_name in enumerate(self.targets):
            for c, u_name in enumerate(self.unknowns):
                H_U[r * T : (r + 1) * T, c * T : (c + 1) * T] = total_J[t_name][u_name]
            for c_z, z_name in enumerate(self.exogenous):
                H_Z[r * T : (r + 1) * T, c_z * T : (c_z + 1) * T] = total_J[t_name][z_name]

        cond_H_U = float(np.linalg.cond(H_U))
        lu, piv = scipy.linalg.lu_factor(H_U)
        G_U_flat = -scipy.linalg.lu_solve((lu, piv), H_Z)

        G_all: dict[str, dict[str, np.ndarray]] = {}
        for c, u_name in enumerate(self.unknowns):
            G_all[u_name] = {}
            for c_z, z_name in enumerate(self.exogenous):
                G_all[u_name][z_name] = G_U_flat[c * T : (c + 1) * T, c_z * T : (c_z + 1) * T]

        for var_name, var_map in total_J.items():
            if var_name in self.unknowns or var_name in self.exogenous:
                continue
            G_all[var_name] = {}
            for z_name in self.exogenous:
                mat = var_map[z_name].copy()
                for u_name in self.unknowns:
                    J_vu = var_map[u_name]
                    if np.any(J_vu != 0.0):
                        mat = mat + J_vu @ G_all[u_name][z_name]
                G_all[var_name][z_name] = mat

        return G_all, H_U, cond_H_U

    def impulse_responses(
        self,
        steady_state: Mapping[str, float],
        params: Mapping[str, float],
        shocks: Mapping[str, np.ndarray],
        *,
        T: int = 100,
        levels: bool = False,
    ) -> SSJDAGResult:
        """Compute linear Sequence-Space impulse responses to arbitrary shock paths `dz`."""
        unknown = [str(name) for name in shocks if name not in self.exogenous]
        if unknown:
            raise ValueError(f"shocks names {unknown}, which are not exogenous in this BlockDAG; "
                             f"exogenous: {list(self.exogenous)}")
        G_all, H_U, cond_H_U = self.ge_jacobians(steady_state, params, T)

        dz_map: dict[str, np.ndarray] = {}
        for z in self.exogenous:
            if z in shocks:
                arr = np.asarray(shocks[z], dtype=np.float64).ravel()
                if np.any(arr[T:] != 0.0):
                    warnings.warn(f"The path of {z!r} has {len(arr)} dates and T={T}: the values after date "
                                  f"{T - 1} are ignored. Raise T to include them.", UserWarning, stacklevel=2)
                pad = np.zeros(T, dtype=np.float64)
                pad[: min(T, len(arr))] = arr[: min(T, len(arr))]
                dz_map[z] = pad
            else:
                dz_map[z] = np.zeros(T, dtype=np.float64)

        data: dict[str, np.ndarray] = {}
        for z in self.exogenous:
            base = float(steady_state.get(z, 0.0)) if levels else 0.0
            data[z] = base + dz_map[z]

        for var_name, z_dict in G_all.items():
            resp = np.zeros(T, dtype=np.float64)
            for z_name, G_vz in z_dict.items():
                if np.any(dz_map[z_name] != 0.0):
                    resp = resp + G_vz @ dz_map[z_name]
            base = float(steady_state.get(var_name, 0.0)) if levels else 0.0
            data[var_name] = base + resp

        res_norm = float(
            max(np.max(np.abs(data[t] - (float(steady_state.get(t, 0.0)) if levels else 0.0))) for t in self.targets)
        )
        df = pd.DataFrame(data, index=pd.RangeIndex(0, T, name="t"))
        return SSJDAGResult(
            paths=df,
            ge_jacobians=G_all,
            H_U_condition=cond_H_U,
            residual_norm=res_norm,
            iterations=1,
            converged=True,
            mode="linear_ssj",
        )

    def solve_nonlinear_transition(
        self,
        steady_state: Mapping[str, float],
        params: Mapping[str, float],
        shocks: Mapping[str, np.ndarray],
        *,
        T: int = 100,
        tol: float = 1e-10,
        max_iter: int = 50,
    ) -> SSJDAGResult:
        """Solve nonlinear transition paths along the DAG by quasi-Newton iteration from $H_U^{-1}$.

        The iteration starts at the linear response, or closer to the steady state
        when a block has no value there, and updates the inverse Jacobian with the
        changes it observes. Check `converged` before using the paths.
        """
        G_all, H_U, cond_H_U = self.ge_jacobians(steady_state, params, T)

        paths: dict[str, np.ndarray] = {
            k: np.full(T, float(v), dtype=np.float64) for k, v in steady_state.items()
        }
        # Seed initial guess from linear SSJ IRF
        lin_res = self.impulse_responses(steady_state, params, shocks, T=T, levels=True)
        for col in lin_res.paths.columns:
            paths[col] = lin_res.paths[col].to_numpy().copy()

        def _eval_dag(u_flat: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
            cur = dict(paths)
            for c, u_name in enumerate(self.unknowns):
                cur[u_name] = u_flat[c * T : (c + 1) * T]
            for blk in self.blocks:
                cur.update(blk.evaluate(cur, steady_state, params, T))
            h_flat = np.concatenate([cur[t] for t in self.targets])
            return h_flat, cur

        u_vec, h_vec, cur_paths = _feasible_start(
            _eval_dag, np.concatenate([paths[u] for u in self.unknowns]),
            np.concatenate([np.full(T, float(steady_state[u])) for u in self.unknowns]))
        u_vec, h_vec, cur_paths, it = _descend(
            _eval_dag, u_vec, h_vec, cur_paths, _SecantInverse(H_U), lambda u: tol, max_iter)
        res_norm = float(np.max(np.abs(h_vec)))
        converged = res_norm <= tol

        df = pd.DataFrame(cur_paths, index=pd.RangeIndex(0, T, name="t"))
        return SSJDAGResult(
            paths=df,
            ge_jacobians=G_all,
            H_U_condition=cond_H_U,
            residual_norm=res_norm,
            iterations=it,
            converged=converged,
            mode="nonlinear_dag_newton",
        )

    def moving_average_matrices(
        self,
        steady_state: Mapping[str, float],
        params: Mapping[str, float],
        *,
        observables: Sequence[str] | None = None,
        T: int = 128,
    ) -> np.ndarray:
        """Extract sequence-space Wold moving-average array `M` of shape `(T, n_obs, n_shocks)`.

        Uses column `0` (date-0 unanticipated shock impulse response) of each
        general-equilibrium Jacobian $G^{Y, Z}_{:, 0}$.
        """
        G_all, _, _ = self.ge_jacobians(steady_state, params, T)
        obs = tuple(observables) if observables is not None else self.unknowns
        n_obs = len(obs)
        n_shocks = len(self.exogenous)
        M = np.zeros((T, n_obs, n_shocks), dtype=np.float64)
        for i, y_name in enumerate(obs):
            for j, z_name in enumerate(self.exogenous):
                if y_name in G_all and z_name in G_all[y_name]:
                    M[:, i, j] = G_all[y_name][z_name][:, 0]
                elif y_name == z_name:
                    M[0, i, j] = 1.0
        return M
