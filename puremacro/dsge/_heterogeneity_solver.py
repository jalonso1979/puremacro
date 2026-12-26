"""Tensor-grid household policies, stationary distributions and sequence Jacobians."""

from __future__ import annotations
from puremacro.core.results import _TabularResultMixin

from dataclasses import dataclass
from itertools import product
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, onenormest, splu


def _maxabs(x):
    return float(np.max(np.abs(x), initial=0.0))


def _col(exprs, env, size):
    if not exprs:
        return np.empty((size, 0))
    return np.column_stack([np.broadcast_to(f.value(env), size) for f in exprs])


def _diff(exprs, env, names, size):
    """Pointwise partials on a grid. No cross-state interpolation here."""
    result = np.zeros((size, len(exprs), len(names)))
    for i, expr in enumerate(exprs):
        for j, key in enumerate(names):
            if key not in expr.names:
                continue
            v = env[key]
            if expr.smooth:
                # Avoid cancellation at e.g. log(1 + pi) around zero inflation.
                result[:, i, j] = np.imag(expr.value(env | {key: v + 1.0e-25j})) / 1.0e-25
            else:
                # abs/sign do not preserve imaginary perturbations.
                h = np.maximum(np.abs(v), 0.001) * 3.0e-6
                result[:, i, j] = (expr.value(env | {key: v + h}) - expr.value(env | {key: v - h})) / (2 * h)
    return result


@dataclass
class HeterogeneousSteadyState:
    aggregate: dict[str, float]
    parameters: dict[str, float]
    grids: dict[str, np.ndarray]
    policies: dict[str, np.ndarray]
    distribution: np.ndarray
    transition: sparse.csr_matrix
    household_residual: float
    scaled_household_residual: float
    binding_nodes: dict[str, int]
    aggregate_residual: float
    distribution_residual: float
    calibrated: tuple[str, ...]
    minimum_multiplier: dict[str, float]
    minimum_slack: dict[str, float]
    outside_grid_mass: dict[str, float]


class System:
    """States carry an exogenous Markov index then one or two lagged assets."""

    def __init__(self, program, env, guess):
        self.program = p = program
        e = p.innovations[0]
        order = list(guess["pol.order"])
        if order != [e] + p.states:
            raise ValueError(f"Policy order must be {[e] + p.states}")
        self.grids = {}
        for n in order:
            value = guess[("shocks." if n == e else "pol.") + "grids." + n]
            if np.iscomplexobj(value) or np.ndim(np.squeeze(value)) != 1:
                raise ValueError(f"Expected a real grid vector for {n}")
            self.grids[n] = np.asarray(value, dtype=float).reshape(-1)
        self.shape = tuple(map(len, self.grids.values()))
        self.size = int(np.prod(self.shape))
        if (
            any(
                len(g) < 2 or not np.isfinite(g).all() or np.any(np.diff(g) <= 0) for g in self.grids.values()
            )
            or self.size > 50_000
            or len(self.grids[e]) > 64
        ):
            raise ValueError("Require increasing finite grids, ≤64 shock nodes and ≤50000 states")
        if np.iscomplexobj(guess["shocks.Pi." + e]):
            raise ValueError("Expected a real transition matrix")
        self.P = np.asarray(guess["shocks.Pi." + e], dtype=float)
        if (
            self.P.shape != (self.shape[0],) * 2
            or not np.isfinite(self.P).all()
            or np.min(self.P) < 0
            or _maxabs(self.P.sum(1) - 1) > 1.0e-11
        ):
            raise ValueError("Expected a row-stochastic Markov matrix")
        self.x = np.column_stack([self._grid(guess["pol.values." + n]) for n in p.controls])
        self.state_ids = [p.controls.index(n) for n in p.states]
        self.sum_ids = [p.controls.index(n) for n in p.sums]
        self.bounds = {
            i: (p.controls.index(eq.bound[0]), eq.bound[1]) for i, eq in enumerate(p.household) if eq.bound
        }
        self.agg = {n: float(guess["agg." + n]) for n in p.variables}
        # The program alone declares which parameters the solver may vary.
        self.free = p.free_parameters
        self.params = {n: float(env[n]) for n in p.parameters if n in env}
        for n in self.free:
            self.params[n] = float(guess[f"free_parameters.{n}.initial_guess"])
        if not np.isfinite(list(self.agg.values()) + list(self.params.values())).all():
            raise ValueError("Nonfinite aggregate or parameter")
        coords = np.meshgrid(*self.grids.values(), indexing="ij")
        self.data = dict(zip([e] + ["-" + n for n in p.states], [a.ravel() for a in coords]))
        self.inputs = [
            s + n
            for n in p.variables + p.shocks
            for s in ("", "-", "+")
            if any(s + n in eq.expr.names for eq in p.household)
        ]
        self.h_equations = [eq.expr for eq in p.household]
        self.a_equations = [eq.expr for eq in p.aggregate]
        self.z_keys = [f"?{i}" for i in range(len(p.terms))]
        self._set_aggregates(self.agg)

    def _set_aggregates(self, levels):
        self.agg = levels
        names = self.program.variables + self.program.shocks
        self.agg_env = {s + n: levels.get(n, 0.0) for n in names for s in ("", "-", "+")}

    def _grid(self, values):
        if np.iscomplexobj(values):
            raise ValueError("Complex policy and histogram entries are unsupported")
        values = np.asarray(values, dtype=float)
        if values.shape != self.shape or not np.isfinite(values).all():
            raise ValueError(f"Policy and histogram arrays must be finite with shape {self.shape}")
        return values.ravel()

    def transition(self, x):
        """Row-stochastic policy lottery P and its partials in each state policy."""
        ids, weights, slopes = [], [], []
        for j, key in zip(self.state_ids, self.program.states):
            y, g = x[:, j], self.grids[key]
            lo = np.clip(np.searchsorted(g, y, side="right") - 1, 0, len(g) - 2)
            inv = 1.0 / (g[lo + 1] - g[lo])
            high = np.clip((y - g[lo]) * inv, 0.0, 1.0)
            ids.append(lo)
            weights.append((1.0 - high, high))
            slope = inv * ((y >= g[0]) & (y <= g[-1]))
            slopes.append((-slope, slope))
        # Each row has n_shocks * 2**n_states destinations.
        offs = list(product((0, 1), repeat=len(ids)))
        corners = np.array(
            [np.ravel_multi_index(tuple(i + b for i, b in zip(ids, o)), self.shape[1:]) for o in offs]
        ).T
        ne, m = self.shape[0], self.size // self.shape[0]
        cols = (corners[:, :, None] + m * np.arange(ne)).astype(np.int32).ravel()
        ptr = np.arange(self.size + 1, dtype=np.int32) * len(offs) * ne
        out = []
        for j in range(-1, len(ids)):
            w = np.array(
                [
                    np.prod([(slopes if i == j else weights)[i][b] for i, b in enumerate(o)], axis=0)
                    for o in offs
                ]
            ).T
            vals = (w.reshape(ne, m, len(offs), 1) * self.P[:, None, None, :]).ravel()
            out.append(sparse.csr_matrix((vals, cols, ptr), shape=(self.size, self.size)))
        return out[0], out[1:]

    def aggregate_env(self, x, d):
        return (
            self.params
            | self.agg_env
            | dict(zip(["@" + name for name in self.program.sums], d @ x[:, self.sum_ids]))
        )

    def future(self, x):
        return self.params | dict(zip(["+" + name for name in self.program.controls], x.T))

    def _household_env(self, x, expected):
        return (
            self.data
            | self.params
            | self.agg_env
            | dict(zip(self.program.controls, x.T))
            | dict(zip(self.z_keys, expected.T))
        )

    def local(self, x, P, dP, z, inputs=()):
        p = self.program
        env = self._household_env(x, P @ z)
        with np.errstate(all="ignore"):
            residual = _col(self.h_equations, env, self.size)
        J = _diff(self.h_equations, env, p.controls + self.z_keys + list(inputs), self.size)
        nz, nx = z.shape[1], len(p.controls)
        B = J[:, :, nx : nx + nz]
        for j, deriv in zip(self.state_ids, dP):
            J[:, :, j] += np.einsum("ijk,ik->ij", B, deriv @ z)
        for i, (j, lower) in self.bounds.items():
            gap = x[:, j] - lower
            # Nonfinite raw residuals must survive projection so the line
            # search rejects an undefined Euler equation, even at a bound.
            active = np.isfinite(residual[:, i]) & (residual[:, i] > 0) & (gap <= 1.0e-12)
            residual[active, i] = gap[active]
            J[active, i, :] = 0.0
            J[active, i, j] = 1.0
        return residual, J[:, :, :nx], B, J[:, :, nx + nz :]

    def linearize(self, x, inputs=()):
        env = self.future(x)
        z = _col(self.program.terms, env, self.size)
        C = _diff(self.program.terms, env, ["+" + name for name in self.program.controls], self.size)
        P, dP = self.transition(x)
        F, A, B, D = self.local(x, P, dP, z, inputs)
        return F, A, B, C, D, P, dP

    def stats(self, d, calibrated):
        x = self.x
        F, A, B, C, D, P, dP = self.linearize(x)
        G = _col(self.a_equations, self.aggregate_env(x, d), 1)
        # Normalize by local first-order sensitivity to proportional changes
        # in policies and continuation terms. Report the raw gap as well.
        z = P @ _col(self.program.terms, self.future(x), self.size)
        scale = 1.0 + np.einsum("ijk,ik->ij", abs(A), abs(x)) + np.einsum("ijk,ik->ij", abs(B), abs(z))
        active, slack, multiplier, outside = {}, {}, {}, {}
        raw = _col(self.h_equations, self._household_env(x, z), self.size)
        for i, (j, lower) in self.bounds.items():
            name = self.program.controls[j]
            gap = x[:, j] - lower
            binding = gap <= 1.0e-12
            active[name] = int(binding.sum())
            if binding.any():
                multiplier[name] = float(np.min(raw[binding, i]))
            if not binding.all():
                slack[name] = float(np.min(gap[~binding]))
        for j, key in zip(self.state_ids, self.program.states):
            grid = self.grids[key]
            outside[key] = float(d[(x[:, j] < grid[0] - 1.0e-12) | (x[:, j] > grid[-1] + 1.0e-12)].sum())
        return HeterogeneousSteadyState(
            dict(self.agg),
            dict(self.params),
            self.grids,
            dict(zip(self.program.controls, [v.reshape(self.shape) for v in x.T])),
            d.reshape(self.shape),
            P,
            _maxabs(F),
            _maxabs(F / scale),
            active,
            _maxabs(G),
            _maxabs(P.T @ d - d),
            calibrated,
            multiplier,
            slack,
            outside,
        )

    def _project(self, trial):
        for j, bound in self.bounds.values():
            trial[:, j] = np.maximum(bound, trial[:, j])
        return trial

    def _warm_start(self, x, options):
        """Start time iteration with independent active-set solves by state.

        Once the continuation values have stabilized enough for inexact
        iteration, use one Newton step per time sweep. Finish with the coupled
        sparse Newton solve below, checking all equations at the new policy.
        """
        limit = options["time_iteration_max_iter"]
        positive = np.all(x > 0, axis=0)
        positive[self.state_ids] = False
        for step in range(min(limit, 500)):
            z = _col(self.program.terms, self.future(x), self.size)
            for it in range(50 if step < 20 else 1):
                F, A, _, _ = self.local(x, *self.transition(x), z)
                if not np.isfinite(F).all():
                    raise ValueError("Nonfinite household residual before enforcing bounds")
                if it == 0 and _maxabs(F) < 0.003:
                    return x, step
                if _maxabs(F) < max(options["time_iteration_solver_tolf"], 1.0e-10):
                    break
                dx = np.linalg.solve(A, -F[:, :, None])[:, :, 0]
                # If the unconstrained step would overshoot a bound, impose
                # the bound and re-solve the remaining local equations.
                for _ in self.bounds:
                    changed = False
                    for i, (j, lo) in self.bounds.items():
                        active = x[:, j] + dx[:, j] < lo - 1.0e-13
                        if np.any(active):
                            A[active, i, :] = 0.0
                            A[active, i, j] = 1.0
                            F[active, i] = x[active, j] - lo
                            changed = True
                    if not changed:
                        break
                    dx = np.linalg.solve(A, -F[:, :, None])[:, :, 0]
                rate = np.ones((len(x), 1))
                for _ in range(16):
                    y = self._project(x + rate * dx)
                    with np.errstate(all="ignore"):
                        trial = self.local(y, *self.transition(y), z)[0]
                    bad = np.max(abs(trial), axis=1) > np.maximum(np.max(abs(F), axis=1) * 1.08, 1.0e-10)
                    bad |= ~np.isfinite(trial).all(axis=1) | (y[:, positive] <= 0).any(axis=1)
                    if not bad.any():
                        break
                    rate[bad] *= 0.5
                else:
                    raise ValueError("Inactive/active policy iteration stalled. Check the initial guess.")
                x = y
        return x, min(limit, 500)

    def _newton(self, x, options, used):
        """Eliminate local controls to leave one sparse system for future terms.

        If F(x, P(x) z)=0 and z=h(x), A is the local derivative including
        interpolation, B=F_expectation and C=h_x. Elimination gives
        dx = u + V P dz and (I - C V P) dz = C u.
        """
        tol = min(options["time_iteration_tol"], options["time_iteration_solver_tolf"])
        # Even subtraction of two asset grid values loses this much precision.
        tol = max(tol, np.finfo(float).eps * 4 * max(1.0, _maxabs(x)))
        for step in range(used, options["time_iteration_max_iter"]):
            F, A, B, C, _, P, _ = self.linearize(x)
            if not np.isfinite(F).all():
                raise ValueError("Nonfinite household residual before enforcing bounds")
            if _maxabs(F) <= tol:
                return x
            dx = _policy_response(A, B, C, P, F[:, :, None])[:, :, 0]
            if _maxabs(dx) < options["time_iteration_solver_tolx"]:
                raise ValueError(f"Policy step vanished with residual {_maxabs(F):g}")
            rate = 1.0
            for _ in range(16):
                y = self._project(x + rate * dx)
                with np.errstate(all="ignore"):
                    trial = self.linearize(y)[0]
                if np.isfinite(trial).all() and _maxabs(trial) <= _maxabs(F) * 1.5:
                    break
                rate *= 0.5
            else:
                raise ValueError(f"Household Newton iteration stalled with residual {_maxabs(F):g}")
            x = y
        raise ValueError("Household policies did not converge within time_iteration_max_iter")

    def _equilibrium_step(self, d):
        """Joint Newton direction including policy, invariant mass and aggregate feedback.

        Columns of dx and dd correspond to a constant correction followed by
        partials with respect to each dated household input. At stationarity
        lagged, current and future levels move together. Innovations stay zero.
        """
        p = self.program
        F, A, B, C, D, P, dP = self.linearize(self.x, self.inputs)
        dx = _policy_response(A, B, C, P, np.concatenate([F[:, :, None], D], axis=2))
        rhs = sum(grad.T @ (d[:, None] * dx[:, j]) for grad, j in zip(dP, self.state_ids))
        rhs[:, 0] += P.T @ d - d
        # Replace a redundant balance equation by sum(dd)=0.
        pivot = np.argmax(d)
        matrix = (sparse.eye(self.size) - P.T).tolil()
        matrix[pivot, :] = 1.0
        rhs[pivot] = 0.0
        dd = splu(matrix.tocsc()).solve(rhs)
        sums = np.einsum("i,ijk->jk", d, dx[:, self.sum_ids]) + self.x[:, self.sum_ids].T @ dd
        env = self.aggregate_env(self.x, d)
        keys = ["@" + n for n in p.sums] + [t + n for t in ("", "-", "+") for n in p.variables]
        G = _col(self.a_equations, env, 1)[0]
        grad = _diff(self.a_equations, env, keys, 1)[0]
        feedback = grad[:, : len(p.sums)] @ sums
        total = grad[:, len(p.sums) :].reshape(len(G), 3, -1).sum(1)
        inputs = [key.lstrip("+-") for key in self.inputs]
        for j, name in enumerate(inputs):
            if name in p.variables:
                total[:, p.variables.index(name)] += feedback[:, j + 1]
        dy = np.linalg.solve(total, -G - feedback[:, 0])
        change = dict(zip(p.variables, dy))
        weights = np.array([1.0] + [change.get(n, 0.0) for n in inputs])
        return dx @ weights, dd @ weights, change

    def refine(self, loaded):
        """Project a validated MAT approximation onto all declared stationary equations."""
        state = loaded
        d = state.distribution.ravel()

        def norm(s):
            return np.max([s.household_residual, s.aggregate_residual, s.distribution_residual])

        for _ in range(15):
            if norm(state) <= 1.0e-11:
                checked = self.stats(_invariant(state.transition), ())
                if norm(checked) <= 1.0e-9:
                    return checked
                d, state = checked.distribution.ravel(), checked
            dx, dd, dy = self._equilibrium_step(d)
            x0, y0 = self.x, self.agg
            for step in range(16):
                rate = 0.5**step
                self.x = self._project(x0 + rate * dx)
                self._set_aggregates({n: float(y0[n] + rate * dy[n]) for n in y0})
                # During Newton iteration the mass direction may cross zero at
                # nearly empty nodes. Recompute nonnegative invariant mass before
                # returning any result to the caller.
                candidate = d + rate * dd
                with np.errstate(all="ignore"):
                    trial = self.stats(candidate, ())
                if norm(trial) < norm(state):
                    state, d = trial, candidate
                    break
            else:
                raise ValueError("Stationary refinement stalled. Check the MAT state and model equations.")
        raise ValueError("Stationary refinement failed to converge at the supplied parameters")

    def compute(self, guess, options):
        from scipy.optimize import least_squares

        self.x, steps = self._warm_start(self._project(self.x), options)
        self.x = self._newton(self.x, options, steps)

        def gaps(theta):
            self.params.update(zip(self.free, theta))
            self.x = self._newton(self.x, options, 0)
            self.mass = _invariant(self.transition(self.x)[0])
            G = _col(self.a_equations, self.aggregate_env(self.x, self.mass), 1)
            return G[0, self.program.targets]

        if self.free:
            initial = [self.params[n] for n in self.free]
            limits = [
                [float(guess.get(f"free_parameters.{n}.{key}", default)) for n in self.free]
                for key, default in [("lower_bound", -np.inf), ("upper_bound", np.inf)]
            ]
            estimate = least_squares(gaps, initial, bounds=limits, xtol=1.0e-12, ftol=1.0e-12, gtol=1.0e-12)
            if not estimate.success:
                raise ValueError(f"Calibration failed to converge: {estimate.message}")
            # A zero target gap need not identify any parameter. The optimizer
            # differentiates the full household and distribution solve. Use
            # a finite-difference rank tolerance, including an absolute floor
            # for parameters that cancel out algebraically.
            if not np.isfinite(estimate.jac).all():
                raise ValueError("Nonfinite calibration target Jacobian")
            singular = np.linalg.svd(estimate.jac, compute_uv=False)
            tol = np.sqrt(np.finfo(float).eps) * len(self.free) * max(1.0, singular[0])
            rank = int(np.count_nonzero(singular > tol))
            if rank < len(self.free):
                raise ValueError(
                    f"Calibration target Jacobian has rank {rank} for "
                    f"{len(self.free)} free parameters {self.free}"
                )
            gaps(estimate.x)
        else:
            gaps(())
        return self.stats(self.mass, self.free)


def _policy_response(A, B, C, P, forcing):
    """Solve the coupled policy derivative with one or several right-hand sides."""
    k = forcing.shape[2]
    R = np.linalg.solve(A, -np.concatenate([forcing, B], axis=2))
    dx = R[:, :, :k]
    n, nz = C.shape[:2]
    if not nz:
        return dx
    # Eliminate local controls first. Only the continuation values couple nodes.
    Q = C @ R
    M = sparse.bmat([[P.multiply(Q[:, i, j + k, None]) for j in range(nz)] for i in range(nz)], format="csc")
    lu = splu(sparse.eye(n * nz, format="csc") - M)
    rhs = Q[:, :, :k].transpose(1, 0, 2).reshape(n * nz, k)
    dz = lu.solve(rhs).reshape(nz, n, k).transpose(1, 0, 2)
    expected = (P @ dz.reshape(n, -1)).reshape(n, nz, k)
    return dx + R[:, :, k:] @ expected


def _invariant(P):
    # Replacing one redundant balance row avoids very slow forward iteration.
    # Choose that row in the unique closed class, never a transient state.
    P = P.copy()
    P.eliminate_zeros()
    n, label = sparse.csgraph.connected_components(P, connection="strong")
    row, col = P.nonzero()
    closed = np.ones(n, dtype=bool)
    closed[label[row[label[row] != label[col]]]] = False
    if closed.sum() != 1:
        raise ValueError("Stationary distribution is not unique")
    pivot = np.flatnonzero(closed[label])[0]
    matrix = (sparse.eye(P.shape[0]) - P.T).tolil()
    matrix[pivot, :] = 1.0
    rhs = np.zeros(P.shape[0])
    rhs[pivot] = 1.0
    d = splu(matrix.tocsc()).solve(rhs)
    if np.min(d) < -1.0e-11 or not np.isfinite(d).all():
        raise ValueError("Invalid stationary distribution")
    d = np.maximum(d, 0)
    return d / d.sum()


@dataclass
class SequenceSolution(_TabularResultMixin):
    horizon: int
    G: dict[str, dict[str, np.ndarray]]
    household_jacobians: dict[str, dict[str, np.ndarray]]
    linear_residual: float
    peak_response: float
    condition_lower_bound: float
    warnings: tuple[str, ...]
    covariance: pd.DataFrame | None
    horizon_diagnostics: pd.DataFrame
    horizon_stable: bool | None

    def filter_innovations(self, innovations: pd.DataFrame) -> pd.DataFrame:
        """Return causal deviations for a supplied history of structural surprises.

        Inputs are in model units. Columns must name all declared aggregate
        shocks, with one row per successive model period. No pre-sample shocks.
        """
        if self.covariance is None:
            raise ValueError("Filtering requires a stochastic shock specification")
        if self.horizon_stable is False:
            raise ValueError("Unstable horizon comparison. Recheck truncation_horizon before filtering.")
        names = list(next(iter(self.G.values())))
        if (
            not isinstance(innovations, pd.DataFrame)
            or innovations.empty
            or not innovations.columns.is_unique
            or set(innovations.columns) != set(names)
        ):
            raise ValueError(f"Supply a nonempty DataFrame with exactly these innovation columns: {names}")
        if (
            isinstance(innovations.index, pd.MultiIndex)
            or not innovations.index.is_unique
            or not innovations.index.is_monotonic_increasing
            or innovations.index.hasnans
        ):
            raise ValueError("Innovation dates must be unique, present and increasing")
        if not all(dtype.kind in "iuf" for dtype in innovations.dtypes):
            raise ValueError("Use real, numeric structural innovations in model units")
        values = innovations[names].to_numpy(dtype=float, na_value=np.nan)
        if not np.isfinite(values).all():
            raise ValueError("Every structural innovation must be finite")
        return pd.DataFrame(
            {
                variable: sum(
                    np.convolve(values[:, j], paths[shock][:, 0])[: len(values)]
                    for j, shock in enumerate(names)
                )
                for variable, paths in self.G.items()
            },
            index=innovations.index,
        )


@dataclass
class HeterogeneitySimulation:
    irfs: dict[str, np.ndarray]
    news: pd.DataFrame | None
    levels: pd.DataFrame | None


def _household_jacobians(system, d, T):
    """Fake-news recursion with the derivative of each policy lottery.

    One column per dated aggregate input. At horizon h the direct policy
    response affects today's sums and tomorrow's distribution. Apply expected
    future policies to the distribution response, then accumulate diagonals.
    """
    inputs, sums = system.inputs, system.program.sums
    ns, nu, ny = system.size, len(inputs), len(sums)
    if not nu:
        return {n: {} for n in sums}
    if max(T * ns * (nu + ny), T * T * nu * ny) > 50_000_000:
        raise ValueError("Reduce the horizon or grid size for household response storage")
    _, A, B, C, D, P, dP = system.linearize(system.x, inputs)
    impact = np.linalg.solve(A, -D)
    backward = np.linalg.solve(A, -B)
    direct = np.empty((ny, T, nu))
    distribution = np.empty((T, ns, nu))
    for h in range(T):
        direct[:, h] = np.einsum("i,ijk->jk", d, impact[:, system.sum_ids])
        distribution[h] = sum(grad.T @ (d[:, None] * impact[:, j]) for grad, j in zip(dP, system.state_ids))
        if C.shape[1]:
            change = C @ impact
            forecast = (P @ change.reshape(ns, -1)).reshape(change.shape)
            impact = backward @ forecast
        else:
            impact = np.zeros_like(impact)
    expected = np.empty((T - 1, ny, ns))
    observable = system.x[:, system.sum_ids]
    for h in range(T - 1):
        # Distribution derivatives sum to zero. Centering before each
        # expectation prevents roundoff on the constant mode from accumulating.
        observable = observable - observable.mean(axis=0)
        expected[h] = observable.T
        observable = P @ observable
    F = np.empty((T, ny, T, nu))
    F[0] = direct
    F[1:] = (expected.reshape(-1, ns) @ distribution.swapaxes(1, 2).reshape(-1, ns).T).reshape(
        T - 1, ny, T, nu
    )
    for h in range(1, T):
        F[h, :, 1:, :] += F[h - 1, :, :-1, :]
    if not np.isfinite(F).all():
        raise ValueError("Nonfinite household sequence Jacobian")
    return {y: {name: F[:, i, :, j] for j, name in enumerate(inputs)} for i, y in enumerate(sums)}


def _jacobian(p, blocks, J, variables, T):
    """Assemble dated aggregate rows, imposing each horizon's own terminal condition."""
    dates = {"": 0, "+": 1, "-": -1}
    shift = {s: sparse.eye(T, k=lag, format="csr") for s, lag in dates.items()}

    rows = []
    for i in range(len(p.aggregate)):
        row = []
        for n in variables:
            block = sparse.csr_matrix((T, T))
            for s in dates:
                key = s + n
                if blocks[key][i]:
                    block += blocks[key][i] * shift[s]
                for y in p.sums:
                    value = blocks["@" + y][i]
                    if value and key in J[y]:
                        block += sparse.csr_matrix(value * J[y][key][:T, :T]) @ shift[s]
            row.append(block)
        rows.append(row)
    return sparse.bmat(rows, format="csc")


def _factor(p, blocks, J, T):
    lhs = _jacobian(p, blocks, J, p.variables, T)
    lu = splu(lhs)
    # A small linear residual may coexist with extreme horizon sensitivity.
    # Estimate conditioning deterministically without forming a dense inverse.
    inverse = LinearOperator(lhs.shape, matvec=lu.solve, rmatvec=lambda v: lu.solve(v, "T"), dtype=float)
    condition = float(sparse.linalg.norm(lhs, 1) * onenormest(inverse, t=1))
    if not np.isfinite(condition) or condition * np.finfo(float).eps >= 0.01:
        raise ValueError(f"Numerically singular aggregate system (condition estimate {condition:.6g})")
    return lhs, lu, condition


def _news_path(p):
    count = max(stop for _, _, stop, _ in p.news)
    shocks = pd.DataFrame(0.0, index=pd.RangeIndex(1, count + 1), columns=p.shocks)
    for name, start, stop, value in p.news:
        shocks.loc[start:stop, name] = value
    return shocks


def _horizon_check(system, d, blocks, J, T, G, condition, residual):
    """Compare like-for-like news paths or unit innovations across truncations.

    A shorter-horizon household Jacobian is a principal submatrix by the
    fake-news recursion. The aggregate system must be reassembled and solved
    again, including its dated shifts. Never truncate the solved responses.
    """
    p = system.program
    if not p.shocks:
        return pd.DataFrame(), None
    news = _news_path(p) if p.news else None
    window = min(10, max(1, T // 2))
    full = np.stack([[G[v][n][:window, 0] for n in p.shocks] for v in p.variables])
    if news is not None:
        full = np.array(
            [sum(G[v][n][:window, : len(news)] @ news[n].to_numpy() for n in p.shocks) for v in p.variables]
        )
    names = p.variables if p.news else [f"{v}_{n}" for v in p.variables for n in p.shocks]

    def record(horizon, cond, error, paths):
        delta = abs(paths - full).max(axis=-1)
        limit = 1.0e-6 + 0.01 * abs(full).max(axis=-1)
        return dict(
            horizon=horizon,
            condition_lower_bound=cond,
            linear_residual=error,
            comparison_periods=window,
            max_abs_change=_maxabs(delta),
            within_tolerance=bool(np.all(delta <= limit)),
            **dict(zip(["impact_" + n for n in names], paths[..., 0].ravel())),
        )

    rows = [record(T, condition, residual, full)]
    candidates = {T // 2, 3 * T // 4}
    longer = T + max(1, T // 6)
    if p.supports_horizon(longer):
        candidates.add(longer)
    for H in sorted(candidates):
        if H < window or H == T or (news is not None and H < len(news)):
            continue
        try:
            sub = J if H < T else _household_jacobians(system, d, H)
            lhs, lu, cond = _factor(p, blocks, sub, H)
            if news is None:
                rhs = np.column_stack(
                    [-_jacobian(p, blocks, sub, [n], H)[:, 0].toarray().ravel() for n in p.shocks]
                )
            else:
                rhs = np.zeros(len(p.variables) * H)
                for n in p.shocks:
                    if news[n].any():
                        rhs -= _jacobian(p, blocks, sub, [n], H)[:, : len(news)] @ news[n].to_numpy()
            paths = lu.solve(rhs)
            err = _maxabs(lhs @ paths - rhs)
            if not np.isfinite(paths).all() or not np.isfinite(err) or err > 1.0e-7:
                raise ValueError("Inaccurate linear solve in horizon comparison")
            if news is None:
                paths = paths.reshape(len(p.variables), H, -1).transpose(0, 2, 1)
            else:
                paths = paths.reshape(len(p.variables), H)
            rows.append(record(H, cond, err, paths[..., :window]))
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            rows.append(dict(horizon=H, within_tolerance=False, error=str(exc)))
    table = pd.DataFrame(rows).set_index("horizon").sort_index()
    return table, bool(table.within_tolerance.all()) if len(table) > 1 else None


def solve(system, state, T):
    p = system.program
    d = state.distribution.ravel()
    J = _household_jacobians(system, d, T)
    names = p.variables + p.shocks
    keys = [s + n for n in names for s in ("", "+", "-")] + ["@" + n for n in p.sums]
    gradient = _diff(system.a_equations, system.aggregate_env(system.x, d), keys, 1)[0]
    blocks = dict(zip(keys, gradient.T))
    lhs, lu, condition = _factor(p, blocks, J, T)
    G = {v: {} for v in p.variables}
    residual = 0.0
    covariance = np.zeros((len(p.variables), len(p.variables)))
    for shock in p.shocks:
        rhs = -_jacobian(p, blocks, J, [shock], T).toarray()
        paths = lu.solve(rhs)
        gap = _maxabs(lhs @ paths - rhs)
        if not np.isfinite(paths).all() or not np.isfinite(gap) or gap > 1.0e-7:
            raise ValueError(f"Unreliable aggregate Jacobians for {shock} (residual {gap:g})")
        residual = max(residual, gap)
        for i, v in enumerate(p.variables):
            G[v][shock] = paths[i * T : (i + 1) * T]
        # Finite moving-average covariance under independent innovations.
        impulse = paths[:, 0].reshape(-1, T) * p.levels.get(shock, 0.0)
        covariance += impulse @ impulse.T
    cov = pd.DataFrame(covariance, index=p.variables, columns=p.variables) if p.levels else None
    peak = max((_maxabs(path) for shocks in G.values() for path in shocks.values()), default=0.0)
    notices = []
    if state.household_residual > 1.0e-6:
        notices.append(f"Approximate stationary policies, household residual {state.household_residual:.6g}.")
    if condition > 1.0e8 or peak > 1.0e4:
        message = (
            f"Potentially unreliable finite-horizon response. Estimated 1-norm condition "
            f"at least {condition:.6g}, peak response {peak:.6g} per unit shock. "
            "Check sensitivity to truncation_horizon before interpreting paths."
        )
        notices.append(message)
        warnings.warn(message, RuntimeWarning, stacklevel=3)
    diagnostics, stable = _horizon_check(system, d, blocks, J, T, G, condition, residual)
    if stable is False:
        failed = diagnostics.index[~diagnostics.within_tolerance].tolist()
        message = (
            f"Responses are sensitive to truncation_horizon or the comparison solve failed at "
            f"{failed}. Treat the declared {T}-period solution as a finite-horizon diagnostic."
        )
        notices.append(message)
        warnings.warn(message, RuntimeWarning, stacklevel=3)
    if any(v <= 1.0e-10 for v in (*state.minimum_multiplier.values(), *state.minimum_slack.values())) or any(
        v > 1.0e-8 for v in state.outside_grid_mass.values()
    ):
        message = (
            "Weakly binding constraints or material grid clipping. Check household boundary diagnostics."
        )
        notices.append(message)
        warnings.warn(message, RuntimeWarning, stacklevel=3)
    return SequenceSolution(T, G, J, residual, peak, condition, tuple(notices), cov, diagnostics, stable)


def responses(program, state, solution, opts):
    p = program
    if p.news:
        shocks = _news_path(p)
        N = len(shocks)
        levels = pd.DataFrame(
            {
                v: state.aggregate[v] + sum(solution.G[v][s][:N, :N] @ shocks[s].to_numpy() for s in p.shocks)
                for v in p.variables
            },
            index=shocks.index,
        )
        return HeterogeneitySimulation({}, shocks, levels)
    irfs = {}
    if opts["irf"]:
        for name in p.shocks:
            scale = 100.0 if opts["relative_irf"] else p.levels.get(name, 0.0)
            for v in p.variables:
                irfs[f"{v}_{name}"] = solution.G[v][name][: opts["irf"], 0] * scale
    return HeterogeneitySimulation(irfs, None, None)
