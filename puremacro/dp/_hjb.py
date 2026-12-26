"""Compile a continuous-time dp model to 1-asset or 2-asset HJB upwind schemes
(``vfi.solve_hjb_achdou`` and ``vfi.solve_two_asset_hjb_achdou``).

Supports:
1. One-asset continuous-time models (1 state, 1 control ``c``) with drift linear
   in ``c`` with slope ``-1`` (Achdou, Han, Lasry, Lions & Moll 2022).
2. Two-asset continuous-time models (2 states: liquid bond ``b`` & illiquid asset ``a``;
   2 controls: consumption ``c`` & deposit ``d``) with liquid drift
   ``y_b(b, a, z) - c - d - chi(d, a)`` and illiquid drift ``s_{a,0}(b, a, z) + d``
   (Kaplan, Moll & Violante 2018).
3. Single-price (``brentq``) and vector-price (``prices(**brackets)`` + ``clear(*eqs)``)
   stationary general equilibrium.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.optimize import brentq, root

from puremacro.dp._expr import (
    ModelSpecError,
    compile_function,
    diff,
    emit,
    parse,
    substitute,
    symbols,
)
from puremacro.dp._felicity import Felicity
from puremacro.dp.processes import Jump
from puremacro.solvers.diagnostics import make_solver_diagnostic_record
from puremacro.vfi.equilibrium import EquilibriumResult
from puremacro.vfi.hjb_achdou import (
    _quadrature_weights,
    solve_hjb_achdou,
    solve_two_asset_hjb_achdou,
)


class HJBPlan:
    """Validated 1-asset or 2-asset HJB compilation of a continuous-time ``Model``;
    quacks like ``_Compiled`` for ``DPSolution`` (names, grids, ``P`` is the generator)."""

    finite = False

    def __init__(self, m: Any):
        self.model = m
        if m._horizon is not None:
            raise ModelSpecError("continuous-time models have an infinite horizon; remove horizon()")
        if m._discrete is not None or m._taste is not None:
            raise ModelSpecError("method='hjb' does not take a discrete choice")
        n_states = len(m._states)
        declared_states = [s for s, _ in m._states]
        if n_states not in (1, 2) or set(m._drift) != set(declared_states):
            raise ModelSpecError(
                "method='hjb' needs 1 or 2 states each with a drift(); got states "
                f"{declared_states} and drifts {sorted(m._drift)}"
            )
        if n_states == 1 and len(m._controls) != 1:
            raise ModelSpecError(f"method='hjb' needs exactly one control; got {m._controls}")
        if n_states == 2 and len(m._controls) != 2:
            raise ModelSpecError(
                f"method='hjb' with two states needs exactly two controls (consumption and deposit); got {m._controls}"
            )
        if len(set(m._controls)) != len(m._controls):
            raise ModelSpecError(f"control names must be distinct; got {m._controls}")
        if m._reward is None:
            raise ModelSpecError("declare the payoff with reward()")
        if m._constraints:
            raise ModelSpecError(
                "method='hjb' takes no subject_to(): the state constraint is the bottom of "
                "the grid and consumption is positive by the first-order condition"
            )
        for name, proc in m._shocks:
            if not isinstance(proc, Jump):
                raise ModelSpecError(f"shock {name!r}: continuous-time models take dp.Jump processes")
        rate = m._rate
        if rate not in m._params or np.ndim(m._params[rate]):
            raise ModelSpecError(f"discount rate {rate!r} must be a scalar parameter")

        clear_eqs = list(getattr(m, "_clear_eqs", [])) if getattr(m, "_clear_eqs", None) else ([m._clear] if m._clear is not None else [])
        if m._prices and not clear_eqs:
            raise ModelSpecError("prices were declared but no clear() condition")
        if clear_eqs and not m._prices:
            raise ModelSpecError("clear() needs a price declared with prices()")
        if m._prices and len(m._prices) != len(clear_eqs):
            raise ModelSpecError(
                f"declared {len(m._prices)} equilibrium prices {list(m._prices)} "
                f"but {len(clear_eqs)} clear() equations; counts must match"
            )

        self.is_two_asset = n_states == 2
        self.state_names = declared_states
        self.state_grids = [g for _, g in m._states]
        self.shock_names = [s for s, _ in m._shocks]
        self.control_names = list(m._controls)
        self.local_names = [n for n, _ in m._locals]
        self.param_names = list(m._params) + list(m._prices)

        names = self.state_names + self.shock_names + self.control_names
        if len(set(names)) != len(names):
            raise ModelSpecError(f"state, shock and control names must be distinct; got {names}")
        from puremacro.dp.model import _check_distinct_kinds

        _check_distinct_kinds(m)

        # Exogenous chain: product of independent jumps, first declared slowest
        if m._shocks:
            chains = [p.generator() for _, p in m._shocks]
            self.z_grids = [g for g, _ in chains]
            A = chains[0][1]
            for _, Ak in chains[1:]:
                A = np.kron(A, np.eye(Ak.shape[0])) + np.kron(np.eye(A.shape[0]), Ak)
            self.P = A
            self._zs = [zc.ravel() for zc in np.meshgrid(*self.z_grids, indexing="ij")]
        else:
            self.z_grids, self.P, self._zs = [], np.zeros((1, 1)), []
        self.n_z = self.P.shape[0]

        timed = self.state_names + self.shock_names
        fns = m._functions
        inl: dict[str, Any] = {}
        for name, expr in m._locals:
            inl[name] = substitute(parse(expr, timed, functions=fns), inl)
        self._inl = inl

        def _parse_ct_node(text: str):
            n = substitute(parse(text, timed, functions=fns), inl)
            for vname, lead in n.variables():
                if lead != 0:
                    raise ModelSpecError(f"continuous-time models have no timing: {vname}({lead:+d}) in {text!r}")
            return n

        reward_node = _parse_ct_node(m._reward)

        if not self.is_two_asset:
            self.a = self.state_grids[0]
            self.cname = self.control_names[0]
            self.dname: str | None = None
            self._drift_node = _parse_ct_node(m._drift[self.state_names[0]])
            self.felicity = Felicity(reward_node, self.cname, None, self.param_names, "method='hjb'", functions=fns)
            self._drift = self._fn("_dp_drift", self._drift_node)
            self._drift_c = self._fn("_dp_drift_c", diff(self._drift_node, self.cname))
        else:
            # Identify consumption control (appears in reward) vs deposit control
            reward_syms = {nm for nm, _ in symbols(reward_node)}
            c_cands = [ctrl for ctrl in self.control_names if ctrl in reward_syms]
            if len(c_cands) != 1:
                raise ModelSpecError(
                    "two-asset method='hjb' requires reward() to depend on exactly one consumption control; "
                    f"controls in reward: {c_cands}"
                )
            self.cname = c_cands[0]
            self.dname = [ctrl for ctrl in self.control_names if ctrl != self.cname][0]
            self.felicity = Felicity(reward_node, self.cname, None, self.param_names, "method='hjb'", functions=fns)

            drift_nodes = {s: _parse_ct_node(m._drift[s]) for s in self.state_names}
            self._drift_2a = {s: self._fn(f"_dp_drift_{s}", drift_nodes[s]) for s in self.state_names}
            self._drift_2a_dc = {s: self._fn(f"_dp_drift_dc_{s}", diff(drift_nodes[s], self.cname)) for s in self.state_names}

            # Provisional grids in declared order during structural derivative probing
            self.liquid_idx = 0
            self.illiquid_idx = 1
            self.b = self.state_grids[0]
            self.a = self.state_grids[1]

            # Probe structural derivatives to classify liquid (b) vs illiquid (a) state
            # Note: deposit cost may contain non-smooth abs(d), so probe d-slope numerically away from d=0
            probe_params = self._probe_params()
            b_cands: list[str] = []
            a_cands: list[str] = []
            for s in self.state_names:
                dc_val = self._call_2a_raw(self._drift_2a_dc[s], 1.0, 0.1, probe_params)
                dd_pos = (
                    self._call_2a_raw(self._drift_2a[s], 1.0, 0.25, probe_params)
                    - self._call_2a_raw(self._drift_2a[s], 1.0, 0.0, probe_params)
                ) / 0.25
                dd_neg = (
                    self._call_2a_raw(self._drift_2a[s], 1.0, 0.0, probe_params)
                    - self._call_2a_raw(self._drift_2a[s], 1.0, -0.25, probe_params)
                ) / 0.25
                if np.allclose(dc_val, -1.0, rtol=0, atol=1e-11):
                    b_cands.append(s)
                elif (
                    np.allclose(dc_val, 0.0, rtol=0, atol=1e-11)
                    and np.allclose(dd_pos, 1.0, rtol=0, atol=1e-11)
                    and np.allclose(dd_neg, 1.0, rtol=0, atol=1e-11)
                ):
                    a_cands.append(s)

            if len(b_cands) != 1 or len(a_cands) != 1 or b_cands[0] == a_cands[0]:
                raise ModelSpecError(
                    "two-asset method='hjb' requires one liquid state with d(drift_b)/dc = -1 and "
                    "one illiquid state with d(drift_a)/dc = 0, d(drift_a)/dd = +1"
                )
            self.liquid_name = b_cands[0]
            self.illiquid_name = a_cands[0]
            self.liquid_idx = self.state_names.index(self.liquid_name)
            self.illiquid_idx = self.state_names.index(self.illiquid_name)
            self.b = self.state_grids[self.liquid_idx]
            self.a = self.state_grids[self.illiquid_idx]

        self._agg = {k: self._fn(f"_dp_agg_{k}", _parse_ct_node(e)) for k, e in m._aggregates.items()}
        self._clear_fns: list[Any] = []
        for idx_c, eq_txt in enumerate(clear_eqs):
            cl = substitute(parse(eq_txt, [], functions=fns), inl)
            ok = set(m._aggregates) | set(self.param_names)
            bad = {n for n, _ in symbols(cl)} - ok
            if bad:
                raise ModelSpecError(f"clear: unknown or state-dependent names {sorted(bad)}")

            def res(name: str, lead: int) -> str:
                return f"g_{name}" if name in m._aggregates else f"p_{name}"

            self._clear_fns.append(
                compile_function(
                    f"_dp_clear_{idx_c}",
                    [f"g_{k}" for k in m._aggregates] + [f"p_{p}" for p in self.param_names],
                    [],
                    emit(cl, res, functions=fns),
                    functions=fns,
                )
            )
        self._clear = self._clear_fns[0] if self._clear_fns else None

    def _probe_params(self) -> dict[str, Any]:
        vals = {f"p_{k}": v for k, v in self.model._params.items()}
        for k, (lo, hi) in self.model._prices.items():
            vals[f"p_{k}"] = 0.5 * (float(lo) + float(hi))
        return vals

    # ------------------------------------------------------------------ codegen
    def _fn(self, fname: str, node: Any):
        states, shocks = set(self.state_names), set(self.shock_names)
        params = set(self.param_names)
        fns = self.model._functions

        def resolve(name: str, lead: int) -> str:
            if name == self.cname:
                return "ctrl_c"
            if self.dname is not None and name == self.dname:
                return "ctrl_d"
            if name in states:
                return f"s_{name}"
            if name in shocks:
                return f"x_{name}"
            if name in params:
                return f"p_{name}"
            raise ModelSpecError(f"{fname.replace('_dp_', '')}: unknown name {name!r}")

        ctrl_args = ["ctrl_c"] + (["ctrl_d"] if self.is_two_asset else [])
        state_args = [f"s_{s}" for s in self.state_names]
        shock_args = [f"x_{s}" for s in self.shock_names] or ["_x_none"]
        return compile_function(
            fname,
            ctrl_args + state_args + shock_args + [f"p_{p}" for p in self.param_names],
            [],
            emit(node, resolve, functions=fns),
            functions=fns,
        )

    def _household_function(self, fname: str, node: Any):
        n = substitute(node, self._inl)
        for name, lead in n.variables():
            if lead != 0:
                raise ModelSpecError(f"continuous-time models have no timing: {name}({lead:+d})")
        return self._fn(fname, n)

    def _call(self, fn: Any, c: Any, params: dict) -> np.ndarray:
        zs = [z[None, :] for z in self._zs] or [np.zeros((1, 1))]
        out = fn(c, self.a[:, None], *zs, *params.values(), xp=np)
        return np.broadcast_to(np.asarray(out, dtype=float), (self.a.size, self.n_z))

    def _call_2a_raw(self, fn: Any, c_val: Any, d_val: Any, params: dict) -> np.ndarray:
        """Evaluate ``fn`` on canonical ``(Nb, Na, Ne)`` grid regardless of state declaration order."""
        nb, na, nz = self.b.size, self.a.size, self.n_z
        b_3d = self.b[:, None, None]
        a_3d = self.a[None, :, None]
        s_args = [b_3d, a_3d] if self.liquid_idx == 0 else [a_3d, b_3d]
        zs = [z[None, None, :] for z in self._zs] or [np.zeros((1, 1, 1))]
        out = fn(c_val, d_val, *s_args, *zs, *params.values(), xp=np)
        return np.broadcast_to(np.asarray(out, dtype=float), (nb, na, nz))

    def _from_canonical_2a(self, arr_3d: np.ndarray) -> np.ndarray:
        """Convert canonical ``(Nb, Na, Ne)`` to declared ``(n_state0, n_state1, Ne)``."""
        if self.liquid_idx == 0:
            return arr_3d
        return np.transpose(arr_3d, (1, 0, 2))

    def param_values(self, prices: dict | None = None) -> dict:
        vals = {f"p_{k}": v for k, v in self.model._params.items()}
        for k in self.model._prices:
            vals[f"p_{k}"] = np.nan if prices is None or k not in prices else float(prices[k])
        return vals

    # ------------------------------------------------------------------ solving
    def income(self, params: dict) -> np.ndarray:
        """The drift at zero consumption, after checking the drift is ``income - c``."""
        for c_test in (0.5, 1.0, 2.0):
            slope = self._call(self._drift_c, np.full((1, 1), c_test), params)
            if not np.allclose(slope, -1.0, rtol=0, atol=1e-12):
                raise ModelSpecError(
                    f"method='hjb' needs a drift linear in {self.cname!r} with slope -1, "
                    f"e.g. 'r*a + w*z - {self.cname}'"
                )
        s0 = np.array(self._call(self._drift, np.zeros((1, 1)), params))
        if not np.all(np.isfinite(s0)):
            raise ModelSpecError("the drift at zero consumption is not finite on the grid")
        return s0

    def _solve_household_2a(self, params: dict, *, tol: float, max_iter: int, kfe: bool):
        # Verify linear consumption and deposit slopes at current parameters
        sa_0 = np.array(self._call_2a_raw(self._drift_2a[self.illiquid_name], 0.0, 0.0, params))
        for c_t, d_t in ((0.5, -0.2), (1.0, 0.15), (2.0, 0.3)):
            sb_dc = self._call_2a_raw(self._drift_2a_dc[self.liquid_name], c_t, d_t, params)
            sa_dc = self._call_2a_raw(self._drift_2a_dc[self.illiquid_name], c_t, d_t, params)
            sa_at_d = self._call_2a_raw(self._drift_2a[self.illiquid_name], c_t, d_t, params)
            if not (
                np.allclose(sb_dc, -1.0, atol=1e-11)
                and np.allclose(sa_dc, 0.0, atol=1e-11)
                and np.allclose(sa_at_d - sa_0, d_t, atol=1e-11)
            ):
                raise ModelSpecError(
                    "two-asset method='hjb' requires drift_b linear in c (slope -1) and "
                    "drift_a = s_{a,0}(b, a, z) + d"
                )

        yb_0 = np.array(self._call_2a_raw(self._drift_2a[self.liquid_name], 0.0, 0.0, params))
        if not (np.all(np.isfinite(yb_0)) and np.all(np.isfinite(sa_0))):
            raise ModelSpecError("two-asset drifts at zero controls must be finite on the grid")

        # Cost function chi(d) = yb_0 - drift_b(0, d) - d and directional derivative away from d=0
        fn_b = self._drift_2a[self.liquid_name]

        def cost_fn(d_arr: np.ndarray) -> np.ndarray:
            return yb_0 - self._call_2a_raw(fn_b, 0.0, d_arr, params) - d_arr

        def cost_deriv_fn(d_arr: np.ndarray) -> np.ndarray:
            eps_d = 1e-7
            # Stay on the same side of 0 when d_arr has small magnitude to respect |d| kink at 0
            step_hi = np.where(d_arr >= 0.0, d_arr + eps_d, np.minimum(d_arr + 0.5 * np.abs(d_arr), -1e-12))
            step_lo = np.where(d_arr >= 0.0, np.maximum(d_arr - 0.5 * np.abs(d_arr), 1e-12), d_arr - eps_d)
            span = np.where(np.abs(step_hi - step_lo) > 1e-15, step_hi - step_lo, eps_d)
            return (cost_fn(step_hi) - cost_fn(step_lo)) / span

        if not np.allclose(cost_fn(np.zeros_like(yb_0)), 0.0, atol=1e-12):
            raise ModelSpecError("two-asset deposit adjustment cost must vanish at d = 0")

        # Fast-path recognition of canonical KMV cost chi_0*|d| + (chi_1/chi_2)*(a + a_bar)*(|d|/(a + a_bar))^chi_2
        p_clean = {k.removeprefix("p_"): float(v) for k, v in params.items() if np.ndim(v) == 0}
        chi_0_cand = float(p_clean.get("chi_0", 0.0))
        chi_1_cand = float(p_clean.get("chi_1", -1.0))
        chi_2_cand = float(p_clean.get("chi_2", 2.0))
        a_bar_cand = float(p_clean.get("a_bar", 0.5))
        use_fast_kmv = False
        if chi_0_cand >= 0.0 and chi_1_cand > 0.0 and chi_2_cand > 1.0 and a_bar_cand > 0.0:
            a_3d = np.broadcast_to(self.a[None, :, None], yb_0.shape)
            scale_a = a_3d + a_bar_cand
            matched_all = True
            for d_probe in (-0.35, 0.15, 0.65):
                d_p_arr = np.full_like(yb_0, d_probe)
                kmv_c = chi_0_cand * abs(d_probe) + (chi_1_cand / chi_2_cand) * scale_a * ((abs(d_probe) / scale_a) ** chi_2_cand)
                if not np.allclose(cost_fn(d_p_arr), kmv_c, rtol=1e-10, atol=1e-10):
                    matched_all = False
                    break
            use_fast_kmv = matched_all

        u, up, inv = self.felicity.funcs(params, float(max(np.max(yb_0 + np.maximum(sa_0, 0.0)), 1.0)))
        rho = float(params[f"p_{self.model._rate}"])
        raw_2a = solve_two_asset_hjb_achdou(
            rho_val=rho,
            b_grid=self.b,
            a_grid=self.a,
            e_grid=np.arange(self.n_z, dtype=float),
            A_z=self.P,
            chi_0=chi_0_cand if use_fast_kmv else 0.0,
            chi_1=chi_1_cand if use_fast_kmv else 1.0,
            chi_2=chi_2_cand if use_fast_kmv else 2.0,
            a_bar=a_bar_cand if use_fast_kmv else 0.5,
            income_b=yb_0,
            drift_a0=sa_0,
            utility=u,
            u_prime=up,
            u_prime_inv=inv,
            custom_cost_fn=None if use_fast_kmv else cost_fn,
            custom_cost_deriv_fn=None if use_fast_kmv else cost_deriv_fn,
            tol=tol,
            max_iter=max_iter,
            compute_kfe=kfe,
        )
        if self.liquid_idx == 1:
            # Re-wrap V, policies, and density in declared (a, b, z) axis order for DPSolution.V parity
            from dataclasses import replace

            raw_2a = replace(
                raw_2a,
                V=self._from_canonical_2a(raw_2a.V),
                c_policy=self._from_canonical_2a(raw_2a.c_policy),
                d_policy=self._from_canonical_2a(raw_2a.d_policy),
                s_b_drift=self._from_canonical_2a(raw_2a.s_b_drift),
                s_a_drift=self._from_canonical_2a(raw_2a.s_a_drift),
                chi_cost=self._from_canonical_2a(raw_2a.chi_cost),
                g_dist=None if raw_2a.g_dist is None else self._from_canonical_2a(raw_2a.g_dist),
                mass_dist=None if raw_2a.mass_dist is None else self._from_canonical_2a(raw_2a.mass_dist),
            )
        return raw_2a

    def solve_household(self, params: dict, *, tol: float, max_iter: int, kfe: bool):
        if self.is_two_asset:
            return self._solve_household_2a(params, tol=tol, max_iter=max_iter, kfe=kfe)
        s0 = self.income(params)
        u, up, inv = self.felicity.funcs(params, float(max(np.max(s0), 1.0)))
        rho = float(params[f"p_{self.model._rate}"])
        return solve_hjb_achdou(
            rho_val=rho,
            a_grid=self.a,
            e_grid=np.arange(self.n_z, dtype=float),
            A_z=self.P,
            income=s0,
            utility=u,
            u_prime=up,
            u_prime_inv=inv,
            tol=tol,
            max_iter=max_iter,
            compute_kfe=kfe,
        )

    def mass(self, raw: Any) -> np.ndarray:
        if self.is_two_asset:
            assert raw.mass_dist is not None
            return np.asarray(raw.mass_dist, dtype=float)
        return raw.g_dist * _quadrature_weights(self.a)[:, None]

    def _eval_fn_at_raw(self, fn: Any, raw: Any, params: dict) -> np.ndarray:
        if not self.is_two_asset:
            return np.array(self._call(fn, raw.c_policy, params))
        c_can = raw.c_policy if self.liquid_idx == 0 else np.transpose(raw.c_policy, (1, 0, 2))
        d_can = raw.d_policy if self.liquid_idx == 0 else np.transpose(raw.d_policy, (1, 0, 2))
        val_can = self._call_2a_raw(fn, c_can, d_can, params)
        return np.array(self._from_canonical_2a(val_can))

    def policy_values(self, expr: str, raw: Any, params: dict) -> np.ndarray:
        timed = self.state_names + self.shock_names
        fn = self._household_function("_dp_policy", parse(expr, timed, functions=self.model._functions))
        return self._eval_fn_at_raw(fn, raw, params)

    def aggregate_values(self, raw: Any, mass: np.ndarray, params: dict) -> dict[str, float]:
        return {k: float(np.sum(mass * self._eval_fn_at_raw(fn, raw, params))) for k, fn in self._agg.items()}

    def clear_residuals(self, aggs: dict[str, float], params: dict) -> np.ndarray:
        return np.array([float(fn(*aggs.values(), *params.values(), xp=np)) for fn in self._clear_fns], dtype=float)

    def solve(self, *, tol: float, max_iter: int, distribution: bool, xtol: float, max_evals: int):
        from puremacro.dp._results import DPSolution
        from puremacro.dp.model import VectorEquilibriumResult

        t0 = time.perf_counter()
        m = self.model
        if not m._prices:
            params = self.param_values()
            raw = self.solve_household(params, tol=tol, max_iter=max_iter, kfe=distribution)
            mass = self.mass(raw) if distribution else None
            aggs = self.aggregate_values(raw, mass, params) if mass is not None else {}
            return DPSolution(
                self, raw, params=params, distribution=mass, aggregates=aggs, method="hjb",
                elapsed=time.perf_counter() - t0,
            )

        if len(m._prices) == 1:
            assert self._clear is not None
            clear_fn = self._clear
            (pname, (lo, hi)), = m._prices.items()
            count = {"n": 0}

            def resid(price: float) -> float:
                count["n"] += 1
                params = self.param_values({pname: price})
                raw = self.solve_household(params, tol=tol, max_iter=max_iter, kfe=True)
                aggs = self.aggregate_values(raw, self.mass(raw), params)
                return float(clear_fn(*aggs.values(), *params.values(), xp=np))

            p_star = brentq(resid, lo, hi, xtol=xtol, maxiter=max_evals)
            params = self.param_values({pname: p_star})
            raw = self.solve_household(params, tol=tol, max_iter=max_iter, kfe=True)
            mass = self.mass(raw)
            aggs = self.aggregate_values(raw, mass, params)
            res = float(clear_fn(*aggs.values(), *params.values(), xp=np))
            eq = EquilibriumResult(
                price=p_star, residual=res, solution=raw, distribution=mass,
                problem=None, n_evals=count["n"],
            )
            return DPSolution(
                self, raw, params=params, distribution=mass, aggregates=aggs,
                prices={pname: p_star}, equilibrium=eq, method="hjb",
                elapsed=time.perf_counter() - t0,
            )

        # Vector-price continuous-time HJB general equilibrium
        p_names = tuple(m._prices.keys())
        k_dim = len(p_names)
        lo_v = np.array([m._prices[k][0] for k in p_names], dtype=float)
        hi_v = np.array([m._prices[k][1] for k in p_names], dtype=float)
        counter = {"n": 0}
        best: dict[str, Any] = {"err": float("inf")}

        def _eval_vec(x_vec: np.ndarray) -> np.ndarray:
            counter["n"] += 1
            p_map = {nm: float(x_vec[i]) for i, nm in enumerate(p_names)}
            params = self.param_values(p_map)
            raw = self.solve_household(params, tol=tol, max_iter=max_iter, kfe=True)
            mass = self.mass(raw)
            aggs = self.aggregate_values(raw, mass, params)
            rv = self.clear_residuals(aggs, params)
            err = float(np.max(np.abs(rv))) if np.all(np.isfinite(rv)) else float("inf")
            if err < best["err"]:
                best.update(err=err, x=x_vec.copy(), p_map=p_map, params=params, raw=raw, mass=mass, aggs=aggs, res=rv.copy())
            return rv

        x0 = 0.5 * (lo_v + hi_v)
        max_fev = max(40, int(max_evals) * k_dim)

        def _obj_x(xv: np.ndarray) -> np.ndarray:
            if counter["n"] >= max_fev:
                return np.asarray(best.get("res", np.ones(k_dim)), dtype=float)
            xc = np.clip(xv, lo_v, hi_v)
            rv = _eval_vec(xc)
            if not np.all(np.isfinite(rv)):
                return np.full(k_dim, 1e6, dtype=float)
            return rv + 1e2 * (xv - xc)

        opt = root(
            _obj_x,
            x0,
            method="hybr",
            options={"eps": 1e-6, "xtol": max(1e-13, float(xtol)), "maxfev": max_fev},
        )
        _eval_vec(np.clip(np.asarray(opt.x, dtype=float), lo_v, hi_v))

        res_vec = np.asarray(best["res"], dtype=float)
        res_dict = {f"eq_{i}": float(res_vec[i]) for i in range(k_dim)}
        max_res = float(np.max(np.abs(res_vec)))
        conv = bool(max_res <= max(float(xtol) * 10.0, 1e-6) and math.isfinite(max_res))
        diag = make_solver_diagnostic_record(
            converged=conv,
            iterations=int(counter["n"]),
            stopping_reason="tolerance_met" if conv else "max_evaluations",
            solver_method="hjb_vector_ge_hybr",
            tolerance=float(xtol),
            is_accurate=conv,
            max_residual=max_res,
            residual_norm=float(np.linalg.norm(res_vec)),
            residual_type="hjb_market_clearing",
            accuracy_tolerance=max(float(xtol) * 10.0, 1e-6),
            residuals=res_dict,
            is_supported=True,
            regime="interior",
            evidence={"prices": dict(best["p_map"])},
        )
        eq_v = VectorEquilibriumResult(
            prices=dict(best["p_map"]),
            residuals=res_dict,
            price=tuple(float(v) for v in best["x"]),
            residual=max_res,
            solution=best["raw"],
            distribution=best["mass"],
            problem=None,
            n_evals=int(counter["n"]),
            converged=conv,
            solver_diagnostics=diag,
        )
        return DPSolution(
            self, best["raw"], params=best["params"], distribution=best["mass"],
            aggregates=best["aggs"], prices=dict(best["p_map"]), equilibrium=eq_v,
            method="hjb", elapsed=time.perf_counter() - t0,
        )
