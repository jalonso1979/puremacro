"""Two-Asset Endogenous Grid Method (EGM) Plan for puremacro.dp.

Compiles and solves two-asset household dynamic programming models with
one liquid asset (e.g. bonds b with gross return 1 + r_b) and one illiquid
asset (e.g. capital/equity a with return 1 + r_a and convex adjustment cost
chi(a', a)).

Supports:
- Declarative models declared via puremacro.dp.Model with two continuous states.
- Vectorized backward EGM step on marginal values (V_a, V_b).
- Stationary joint distribution mu(a, b, s) via 2D bilinear lottery matrix.
- Evaluation of arbitrary model locals, choices, and aggregates on the (a, b, s) grid.
"""
from __future__ import annotations
from puremacro.core.results import _TabularResultMixin

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse as sp

from puremacro.dp._expr import ModelSpecError, parse
from puremacro.models.hank_sequence_space import (
    _TA_C_FLOOR,
    _TA_EGM_MAX_ITER,
    _TA_EGM_TOL,
    _build_transition_matrix_2d,
    _stationary_distribution_2d,
    _two_asset_cost,
    _two_asset_expectation,
    _two_asset_floored_states,
    _two_asset_forward,
    _two_asset_step,
    _TwoAssetHouseholdBlock,
)


def _sparse_portfolio_distribution(ap, bp, a, b, P):
    """Column-stochastic lottery and invariant mass on its unique closed class."""
    from puremacro.models.hank_sequence_space import _lottery_2d

    n, nz = ap.size, len(P)
    al, ah, wal, wah, bl, bh, wbl, wbh = _lottery_2d(ap, bp, a, b)
    origin = np.arange(n)
    rows, weights = [], []
    for ia, wa in ((al, wal), (ah, wah)):
        for ib, wb in ((bl, wbl), (bh, wbh)):
            destination = (ia * len(b) + ib) * nz
            for j in range(nz):
                rows.append((destination + j).ravel())
                weights.append((wa * wb * P[:, j]).ravel())
    entries = (np.concatenate(rows), np.tile(origin, len(rows)))
    matrix = sp.csc_matrix((np.concatenate(weights), entries), shape=(n, n))
    matrix.eliminate_zeros()

    # A closed component has no positive-probability edges leaving it.
    count, labels = sp.csgraph.connected_components(matrix, connection="strong")
    dst, src = matrix.nonzero()
    closed = np.ones(count, dtype=bool)
    closed[labels[src[labels[src] != labels[dst]]]] = False
    if closed.sum() != 1:
        raise RuntimeError("multiple recurrent classes in the joint portfolio process")
    keep = np.flatnonzero(closed[labels])
    law = matrix[keep][:, keep]
    # Pin one accessible recurrent node instead of inserting a dense row.
    k = int(np.asarray(law.sum(axis=1)).argmax())
    system = sp.eye(len(keep), format="csc") - law
    system += sp.csc_matrix(([1.], ([k], [k])), shape=law.shape)
    rhs = np.zeros(len(keep))
    rhs[k] = 1.
    p = sp.linalg.spsolve(system, rhs)
    if not np.isfinite(p).all() or p.min() < -1e-10 * max(1., p.max()) or p.max() <= 0:
        raise RuntimeError("invalid stationary portfolio distribution")
    mass = np.zeros(n)
    mass[keep] = np.maximum(0., p)
    mass /= mass.sum()
    if np.max(np.abs(matrix @ mass - mass)) > 1e-10:
        raise RuntimeError("invalid stationary portfolio flow balance")
    return matrix, mass.reshape(ap.shape)


@dataclass
class TwoAssetHouseholdSolution(_TabularResultMixin):
    """Raw solution of a two-asset household dynamic program."""

    V: np.ndarray             # (n_a, n_b, n_s) value function
    Va: np.ndarray            # (n_a, n_b, n_s) marginal value of illiquid asset
    Vb: np.ndarray            # (n_a, n_b, n_s) marginal value of liquid asset
    c: np.ndarray             # (n_a, n_b, n_s) consumption policy
    aprime: np.ndarray        # (n_a, n_b, n_s) next illiquid asset policy
    bprime: np.ndarray        # (n_a, n_b, n_s) next liquid asset policy
    d: np.ndarray             # (n_a, n_b, n_s) net deposit into illiquid asset
    chi: np.ndarray           # (n_a, n_b, n_s) adjustment cost
    n_iter: int
    sup_norm: float
    r_a: float                # return on illiquid asset
    r_b: float                # return on liquid asset
    w: float                  # non-financial wage / income
    converged: bool = True
    hh_block: _TwoAssetHouseholdBlock | None = field(default=None, repr=False)
    policy_d: np.ndarray | None = None
    choice_prob: np.ndarray | None = None


@dataclass
class TwoAssetLifeCycleSolution(_TabularResultMixin):
    """Age-indexed solution of a finite-horizon two-asset dynamic program.

    ``V`` has flattened endogenous state shape ``(horizon, n_s0 * n_s1, n_s)`` in the
    declared state order for ``DPSolution`` parity, while ``V_grid``, ``Va``, ``Vb``,
    ``c``, ``aprime``, ``bprime``, ``d``, ``chi``, and ``distribution_grid`` carry full
    canonical ``(horizon, n_a, n_b, n_s)`` 4D structure.
    """

    V: np.ndarray
    V_grid: np.ndarray
    Va: np.ndarray
    Vb: np.ndarray
    c: np.ndarray
    aprime: np.ndarray
    bprime: np.ndarray
    d: np.ndarray
    chi: np.ndarray
    distribution_grid: np.ndarray
    horizon: int
    endo_shape: tuple[int, int]
    r_a: np.ndarray
    r_b: np.ndarray
    w: np.ndarray
    converged: bool = True
    policy_d: np.ndarray | None = None
    choice_prob: np.ndarray | None = None


class TwoAssetEGMPlan:
    """Validated Two-Asset EGM Plan for a two-state ``_Compiled`` model."""

    def __init__(self, comp: Any):
        m = comp.model
        if len(comp.state_names) != 2:
            raise ModelSpecError(
                f"TwoAssetEGMPlan requires exactly two continuous states; got {comp.state_names}"
            )
        if m._discrete is not None or len(comp.z_grids) > 1:
            raise ModelSpecError(
                "two-asset EGM supports no discrete choice and at most one productivity shock"
            )
        self.comp = comp
        from puremacro.dp._two_asset_spec import recognize
        self.cname = self._find_consumption_local()
        illiquid_name, liquid_name, self.parameter_bindings = recognize(comp, self.cname)

        self.illiquid_name = illiquid_name
        self.liquid_name = liquid_name
        self.illiquid_idx = comp.state_names.index(illiquid_name)
        self.liquid_idx = comp.state_names.index(liquid_name)

        self.a_grid = np.asarray(comp.state_grids[self.illiquid_idx], dtype=float)
        self.b_grid = np.asarray(comp.state_grids[self.liquid_idx], dtype=float)
        self.n_a = len(self.a_grid)
        self.n_b = len(self.b_grid)

        # Idiosyncratic productivity shock
        if comp.z_grids:
            self.s_grid = np.asarray(comp.z_grids[0], dtype=float)
        else:
            self.s_grid = np.ones(1, dtype=float)
        self.n_s = len(self.s_grid)
        self.pi_s = np.asarray(comp.P, dtype=float)
        self.n_z = self.n_s

        # Look for consumption local
        self.cname = self._find_consumption_local()
        positive = (parse(f"{self.cname} > 0"), parse(f"0 < {self.cname}"))
        if any(node not in positive for node in comp.constraints):
            raise ModelSpecError("two-asset EGM supports only the explicit consumption > 0 constraint")
        from puremacro.dsge._ast import Call, Const, Param

        reward = comp.reward
        if not (isinstance(reward, Call) and reward.args and reward.args[0] == Param(self.cname)
                and ((reward.func.lower() in ("log", "ln") and len(reward.args) == 1)
                     or (reward.func.lower() == "crra" and len(reward.args) == 2
                         and isinstance(reward.args[1], (Const, Param))))):
            raise ModelSpecError("two-asset EGM requires reward crra(consumption, gamma) or log(consumption)")
        self._c_fn = comp._household_function(
            "_dp_two_asset_c", parse(self.cname, comp.state_names)
        )
        if not m._prices:
            self._validate_model(comp.param_values(), age=0 if comp.finite else None)

        # Wire policy and evaluation hooks into comp
        comp.evaluate = self.evaluate
        comp.policy_values = self.policy_values

    def _find_consumption_local(self) -> str:
        for name, _ in self.comp.locals:
            if name.lower() in ("c", "cons", "consumption"):
                return name
        raise ModelSpecError("two-asset EGM requires a consumption local named c, cons or consumption")

    def _extract_params(self, params: dict[str, Any], age: int | None = None) -> dict[str, float]:
        # Normalize compiled p_ names and aliases once; slice age-varying parameters when age is given.
        def _at_age(val: Any) -> float:
            if np.ndim(val):
                idx = 0 if age is None else int(age)
                return float(np.asarray(val, dtype=float)[idx])
            return float(val)

        normalized = {name.removeprefix("p_"): _at_age(value) for name, value in params.items()}
        missing = set(self.parameter_bindings.values()) | {self.comp.model._beta}
        missing -= normalized.keys()
        if missing:
            raise ModelSpecError(f"two-asset EGM missing parameter bindings: {sorted(missing)}")
        values = {role: float(normalized[name]) for role, name in self.parameter_bindings.items()}
        values["beta"] = float(normalized[self.comp.model._beta])
        from puremacro.dsge._ast import Const, Param
        reward = self.comp.reward
        if reward.func.lower() in ("log", "ln"):
            values["gamma"] = 1.0
        else:
            gamma = reward.args[1]
            if isinstance(gamma, Param) and gamma.name not in normalized:
                raise ModelSpecError(f"two-asset EGM curvature must bind a declared parameter: {gamma.name}")
            values["gamma"] = float(gamma.value if isinstance(gamma, Const) else normalized[gamma.name])
        return values

    def _call(self, fn, ap, bp, a, b, s, params, age: int | None = None):
        nxt, cur = ([ap, bp], [a, b]) if self.illiquid_idx == 0 else ([bp, ap], [b, a])
        age_args = [int(0 if age is None else age)] if self.comp.finite else []
        return fn(*nxt, *cur, s, *age_args, *(params[f"p_{k}"] for k in self.comp.param_names), xp=np)

    def _validate_model(self, params: dict[str, Any], age: int | None = None) -> None:
        """Reject declarations outside the built-in CRRA/convex-cost problem."""
        p = self._extract_params(params, age=age)
        if not all(np.isfinite(v) for v in p.values()):
            raise ModelSpecError("two-asset EGM parameters must be finite")
        if not (0 < p["beta"] < 1 and p["gamma"] > 0 and p["r_b"] > -1
                and p["r_a"] > -1 and p["w"] > 0 and p["chi_0"] > 0
                and p["chi_1"] >= 1 and p["a_bar"] > 0):
            raise ModelSpecError("two-asset EGM requires 0 < beta < 1, positive gamma, w, chi_0, "
                                 "a_bar, chi_1 >= 1 and gross returns > 0")
        if self.a_grid[0] < 0 or min(self.n_a, self.n_b) < 2:
            raise ModelSpecError("two-asset EGM needs at least two grid nodes per asset and nonnegative illiquid assets")

        def probes(grid):
            return np.unique(np.r_[grid[::max(1, len(grid) // 7)], grid[-1],
                                   np.linspace(grid[0], grid[-1], 7)])

        a, b, ap, bp, s = np.meshgrid(probes(self.a_grid), probes(self.b_grid),
                                     probes(self.a_grid), probes(self.b_grid), self.s_grid,
                                     indexing="ij", sparse=True)
        cost = _two_asset_cost(ap, a, p["r_a"], p["chi_0"], p["chi_1"], p["a_bar"])[0]
        expected_c = (1 + p["r_b"]) * b + (1 + p["r_a"]) * a + p["w"] * s - ap - bp - cost
        declared_c = np.broadcast_to(self._call(self._c_fn, ap, bp, a, b, s, params, age=age), expected_c.shape)
        if not np.allclose(declared_c, expected_c, rtol=1e-10, atol=1e-10):
            raise ModelSpecError("two-asset EGM requires c = (1+r_b)*b + (1+r_a)*a + w*s "
                                 "- a(+1) - b(+1) - chi with the supported convex adjustment cost")
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            u = np.broadcast_to(self._call(self.comp.household, ap, bp, a, b, s, params, age=age), expected_c.shape)
            expected_u = (np.log(expected_c) if p["gamma"] == 1 else
                          (expected_c ** (1 - p["gamma"]) - 1) / (1 - p["gamma"]))
        feasible = expected_c > 0
        if not np.array_equal(np.isfinite(u), feasible):
            raise ModelSpecError("two-asset EGM supports exactly the consumption > 0 constraint")
        if not np.allclose(u[feasible], expected_u[feasible], rtol=1e-9, atol=1e-9):
            raise ModelSpecError("two-asset EGM requires reward crra(consumption, gamma) or log(consumption)")

    def solve_household(
        self,
        params: dict[str, Any],
        tol: float = _TA_EGM_TOL,
        max_iter: int = _TA_EGM_MAX_ITER,
        c0: np.ndarray | None = None,
        *, sparse_stationary: bool = False,
    ) -> TwoAssetHouseholdSolution:
        """Solve the two-asset stationary household problem on (a, b, s)."""
        if not np.isfinite(tol) or tol <= 0 or int(max_iter) != max_iter or max_iter < 1:
            raise ValueError("tol must be finite and positive and max_iter must be a positive integer")
        self._validate_model(params)
        p = self._extract_params(params)
        beta, gamma = p["beta"], p["gamma"]
        r_b, r_a, w = p["r_b"], p["r_a"], p["w"]
        chi_0, chi_1, a_bar = p["chi_0"], p["chi_1"], p["a_bar"]

        na, nb, ns = self.n_a, self.n_b, self.n_s
        a_grid, b_grid, s_grid = self.a_grid, self.b_grid, self.s_grid
        pi_s = self.pi_s

        # Initial guess for marginal values
        cash0 = (
            (1.0 + r_b) * b_grid[None, :, None]
            + (1.0 + r_a) * a_grid[:, None, None]
            + w * s_grid[None, None, :]
        )
        c_guess = np.maximum(0.05 * cash0, _TA_C_FLOOR) if c0 is None else np.asarray(c0, dtype=float)
        if c_guess.shape != (na, nb, ns) or not np.all(np.isfinite(c_guess) & (c_guess > 0)):
            raise ValueError(f"c0 must be positive and finite with shape {(na, nb, ns)}")
        uc0 = c_guess ** (-gamma)
        Vb = (1.0 + r_b) * uc0
        Va = (1.0 + r_a) * uc0

        converged = False
        resid = float("nan")
        c = ap = bp = d = chi = np.zeros((na, nb, ns))

        for it in range(1, int(max_iter) + 1):
            Va_new, Vb_new, c_new, ap_new, bp_new, d_new, chi_new = _two_asset_step(
                Va, Vb, a_grid, b_grid, s_grid, pi_s, beta, gamma, r_b, r_a, w, chi_0, chi_1, a_bar
            )
            step_c = np.max(np.abs(c_new - c))
            step_a = np.max(np.abs(ap_new - ap))
            step_b = np.max(np.abs(bp_new - bp))
            resid = float(max(step_c, step_a, step_b))

            Va, Vb, c, ap, bp, d, chi = (
                Va_new,
                Vb_new,
                c_new,
                ap_new,
                bp_new,
                d_new,
                chi_new,
            )
            if resid < tol:
                converged = True
                break

        if not converged:
            warnings.warn(f"two-asset EGM did not converge: policy residual {resid:.3e} "
                          f"after {it} iterations", RuntimeWarning, stacklevel=2)
        if _two_asset_floored_states(a_grid, b_grid, s_grid, r_b, r_a, w, ap, bp, chi):
            raise RuntimeError("two-asset EGM consumption floor binds: the budget is infeasible on this grid")

        # Stationary distribution
        if sparse_stationary:
            Lam, D_ss = _sparse_portfolio_distribution(ap, bp, a_grid, b_grid, pi_s)
        else:
            Lam = _build_transition_matrix_2d(ap, bp, a_grid, b_grid, pi_s)
            D_ss = _stationary_distribution_2d(Lam).reshape((na, nb, ns))
        stat_ok = bool(np.all(np.isfinite(D_ss)) and abs(D_ss.sum() - 1.0) < 1e-10
                       and np.max(np.abs(Lam @ D_ss.ravel() - D_ss.ravel())) < 1e-10)
        converged = converged and stat_ok

        # Reconstruct total value function V by policy evaluation
        u_val = self._call(self.comp.household, ap, bp, a_grid[:, None, None],
                          b_grid[None, :, None], s_grid[None, None, :], params)
        declared_c = self._call(self._c_fn, ap, bp, a_grid[:, None, None],
                                b_grid[None, :, None], s_grid[None, None, :], params)
        if not np.all(np.isfinite(u_val)) or not np.allclose(declared_c, c, rtol=1e-10, atol=1e-10):
            raise ModelSpecError("two-asset EGM policy violates the declared budget or feasible set")
        # Solve (I - beta * Lam^T) V = u
        N = na * nb * ns
        eye_N = sp.eye(N, format="csc")
        T_mat = sp.csc_matrix(Lam.T)
        V_flat = sp.linalg.spsolve(eye_N - beta * T_mat, u_val.ravel())
        V = V_flat.reshape((na, nb, ns))

        hh = _TwoAssetHouseholdBlock(
            a_grid=a_grid,
            b_grid=b_grid,
            s_grid=s_grid,
            pi_s=pi_s,
            beta=beta,
            gamma=gamma,
            r_b_ss=r_b,
            r_a_ss=r_a,
            w_ss=w,
            chi_0=chi_0,
            chi_1=chi_1,
            a_bar=a_bar,
            Va_ss=Va,
            Vb_ss=Vb,
            c_ss=c,
            d_ss=d,
            a_ss=ap,
            b_ss=bp,
            chi_ss=chi,
            D_ss=D_ss,
            Lambda=Lam,
            converged=converged,
            iterations=it,
            residual=resid,
            tol=tol,
        )

        return TwoAssetHouseholdSolution(
            V=V,
            Va=Va,
            Vb=Vb,
            c=c,
            aprime=ap,
            bprime=bp,
            d=d,
            chi=chi,
            n_iter=it,
            sup_norm=resid,
            r_a=r_a,
            r_b=r_b,
            w=w,
            converged=converged,
            hh_block=hh,
        )

    def _to_declared_flat_lc(self, arr_4d: np.ndarray) -> np.ndarray:
        """Convert ``(J, n_a, n_b, n_s)`` into ``(J, n_s0 * n_s1, n_s)`` in declared state order."""
        J_len = arr_4d.shape[0]
        if self.illiquid_idx == 0:
            return arr_4d.reshape(J_len, self.n_a * self.n_b, self.n_s)
        return np.transpose(arr_4d, (0, 2, 1, 3)).reshape(J_len, self.n_b * self.n_a, self.n_s)

    def solve_life_cycle(self, params: dict[str, Any]) -> TwoAssetLifeCycleSolution:
        """Solve finite-horizon ``horizon(T)`` two-asset life-cycle problem by backward 2D EGM induction."""
        m = self.comp.model
        J = int(m._horizon or 0)
        if J < 1:
            raise ModelSpecError("solve_life_cycle requires horizon(T) with T >= 1")

        surv = np.ones(J, dtype=float) if m._survival is None else np.asarray(m._survival, dtype=float)
        if surv.shape != (J,) or np.any(surv <= 0.0) or np.any(surv > 1.0):
            raise ModelSpecError(f"survival must be a length-{J} array in (0, 1]")

        na, nb, ns = self.n_a, self.n_b, self.n_s
        a_grid, b_grid, s_grid = self.a_grid, self.b_grid, self.s_grid
        pi_s = self.pi_s

        age_p = []
        for j in range(J):
            self._validate_model(params, age=j)
            age_p.append(self._extract_params(params, age=j))

        # Optional terminal value V_T of shape (n_a, n_b, n_s) or (n_s0 * n_s1, n_s)
        V_term_3d: np.ndarray | None = None
        Va_term: np.ndarray | None = None
        Vb_term: np.ndarray | None = None
        if m._terminal is not None:
            term_raw = np.asarray(m._terminal, dtype=float)
            decl_shape_3d = (na, nb, ns) if self.illiquid_idx == 0 else (nb, na, ns)
            if term_raw.shape == (na * nb, ns):
                term_decl = term_raw.reshape(decl_shape_3d)
                V_term_3d = term_decl if self.illiquid_idx == 0 else np.transpose(term_decl, (1, 0, 2))
            elif term_raw.shape == decl_shape_3d:
                V_term_3d = term_raw if self.illiquid_idx == 0 else np.transpose(term_raw, (1, 0, 2))
            elif term_raw.shape == (na, nb, ns):
                V_term_3d = term_raw
            else:
                raise ModelSpecError(
                    f"two-asset EGM terminal value must have shape {(na, nb, ns)} or {(na * nb, ns)}; got {term_raw.shape}"
                )
            Va_term = np.gradient(V_term_3d, a_grid, axis=0)
            Vb_term = np.gradient(V_term_3d, b_grid, axis=1)
            if not (np.all(np.isfinite(Va_term)) and np.all(np.isfinite(Vb_term)) and np.all(Va_term > 0) and np.all(Vb_term > 0)):
                raise ModelSpecError("two-asset EGM requires a terminal value strictly increasing in both assets")

        V_grid = np.empty((J, na, nb, ns), dtype=float)
        Va = np.empty((J, na, nb, ns), dtype=float)
        Vb = np.empty((J, na, nb, ns), dtype=float)
        c = np.empty((J, na, nb, ns), dtype=float)
        ap = np.empty((J, na, nb, ns), dtype=float)
        bp = np.empty((J, na, nb, ns), dtype=float)
        d_arr = np.empty((J, na, nb, ns), dtype=float)
        chi_arr = np.empty((J, na, nb, ns), dtype=float)
        ra_vec = np.array([p["r_a"] for p in age_p], dtype=float)
        rb_vec = np.array([p["r_b"] for p in age_p], dtype=float)
        w_vec = np.array([p["w"] for p in age_p], dtype=float)

        for j in range(J - 1, -1, -1):
            pj = age_p[j]
            beta_eff = pj["beta"] * float(surv[j])
            gamma = pj["gamma"]
            r_b, r_a, w = pj["r_b"], pj["r_a"], pj["w"]
            chi_0, chi_1, a_bar = pj["chi_0"], pj["chi_1"], pj["a_bar"]

            if j == J - 1 and V_term_3d is None:
                # Exact last-period consumption maximization with V_J == 0:
                # b'_{J-1} = b_min, and a'_{J-1} minimizes a' + chi(a', a) over [a_min, a_max]:
                # 1 + chi_d(a', a) = 0 => (1 + r_a)a - a' = (a + a_bar) * chi_0^(-1/chi_1)
                a_3d = np.broadcast_to(a_grid[:, None, None], (na, nb, ns))
                b_3d = np.broadcast_to(b_grid[None, :, None], (na, nb, ns))
                s_3d = np.broadcast_to(s_grid[None, None, :], (na, nb, ns))
                opt_withdraw = (a_3d + a_bar) * (chi_0 ** (-1.0 / chi_1))
                ap_j = np.clip((1.0 + r_a) * a_3d - opt_withdraw, a_grid[0], a_grid[-1])
                bp_j = np.full((na, nb, ns), b_grid[0], dtype=float)
                chi_j, _, chi_a_j, _ = _two_asset_cost(ap_j, a_3d, r_a, chi_0, chi_1, a_bar)
                cash_j = (1.0 + r_b) * b_3d + (1.0 + r_a) * a_3d + w * s_3d
                c_j = cash_j - ap_j - bp_j - chi_j
                if np.any(c_j <= _TA_C_FLOOR):
                    raise RuntimeError("two-asset EGM terminal consumption floor binds: infeasible budget at last age")
                uc_j = c_j ** (-gamma)
                Vb_j = (1.0 + r_b) * uc_j
                Va_j = (1.0 + r_a - chi_a_j) * uc_j
                d_j = ap_j - (1.0 + r_a) * a_3d
                u_j = np.log(c_j) if gamma == 1.0 else (c_j ** (1.0 - gamma) - 1.0) / (1.0 - gamma)
                V_grid[j] = u_j
                Va[j], Vb[j], c[j], ap[j], bp[j], d_arr[j], chi_arr[j] = (
                    Va_j, Vb_j, c_j, ap_j, bp_j, d_j, chi_j
                )
            else:
                Va_nxt = Va_term if j == J - 1 else Va[j + 1]
                Vb_nxt = Vb_term if j == J - 1 else Vb[j + 1]
                V_nxt = V_term_3d if j == J - 1 else V_grid[j + 1]
                assert Va_nxt is not None and Vb_nxt is not None and V_nxt is not None
                Va_j, Vb_j, c_j, ap_j, bp_j, d_j, chi_j = _two_asset_step(
                    Va_nxt, Vb_nxt, a_grid, b_grid, s_grid, pi_s,
                    beta_eff, gamma, r_b, r_a, w, chi_0, chi_1, a_bar,
                )
                if _two_asset_floored_states(a_grid, b_grid, s_grid, r_b, r_a, w, ap_j, bp_j, chi_j):
                    raise RuntimeError(f"two-asset EGM consumption floor binds at age {j}: infeasible budget")
                u_j = np.log(c_j) if gamma == 1.0 else (c_j ** (1.0 - gamma) - 1.0) / (1.0 - gamma)
                cont_j = _two_asset_expectation(V_nxt, ap_j, bp_j, a_grid, b_grid, pi_s)
                V_grid[j] = u_j + beta_eff * cont_j
                Va[j], Vb[j], c[j], ap[j], bp[j], d_arr[j], chi_arr[j] = (
                    Va_j, Vb_j, c_j, ap_j, bp_j, d_j, chi_j
                )

        # Forward cohort 2D lottery distribution propagation across ages 0..J-1
        from puremacro.vfi.finite_horizon import _z_stationary

        if m._newborns is None:
            mu0_3d = np.zeros((na, nb, ns), dtype=float)
            mu0_3d[0, 0, :] = _z_stationary(pi_s)
        else:
            nb_raw = np.asarray(m._newborns, dtype=float)
            decl_3d = (na, nb, ns) if self.illiquid_idx == 0 else (nb, na, ns)
            if nb_raw.shape == (na * nb, ns):
                nb_decl = nb_raw.reshape(decl_3d)
                mu0_3d = nb_decl if self.illiquid_idx == 0 else np.transpose(nb_decl, (1, 0, 2))
            elif nb_raw.shape == decl_3d:
                mu0_3d = nb_raw if self.illiquid_idx == 0 else np.transpose(nb_raw, (1, 0, 2))
            else:
                raise ModelSpecError(f"newborns must have shape {(na * nb, ns)} or {decl_3d}; got {nb_raw.shape}")
            mu0_3d = mu0_3d / float(mu0_3d.sum())

        dist_grid = np.empty((J, na, nb, ns), dtype=float)
        dist_grid[0] = mu0_3d
        for j in range(J - 1):
            dist_grid[j + 1] = _two_asset_forward(dist_grid[j], ap[j], bp[j], a_grid, b_grid, pi_s)

        endo_sh = (na, nb) if self.illiquid_idx == 0 else (nb, na)
        return TwoAssetLifeCycleSolution(
            V=self._to_declared_flat_lc(V_grid),
            V_grid=V_grid,
            Va=Va,
            Vb=Vb,
            c=c,
            aprime=ap,
            bprime=bp,
            d=d_arr,
            chi=chi_arr,
            distribution_grid=dist_grid,
            horizon=J,
            endo_shape=endo_sh,
            r_a=ra_vec,
            r_b=rb_vec,
            w=w_vec,
            converged=True,
        )

    def distribution(self, sol: TwoAssetHouseholdSolution | TwoAssetLifeCycleSolution) -> np.ndarray:
        """Stationary distribution ``mu(a, b, s)`` or finite-horizon cohort distribution ``(T, n_s0*n_s1, n_s)``."""
        if isinstance(sol, TwoAssetLifeCycleSolution):
            return self._to_declared_flat_lc(sol.distribution_grid)
        if sol.hh_block is not None:
            return sol.hh_block.D_ss
        Lam = _build_transition_matrix_2d(sol.aprime, sol.bprime, self.a_grid, self.b_grid, self.pi_s)
        return _stationary_distribution_2d(Lam).reshape((self.n_a, self.n_b, self.n_s))

    def evaluate(
        self,
        fn: Any,
        sol: TwoAssetHouseholdSolution | TwoAssetLifeCycleSolution,
        params: dict[str, Any],
        age: int | None = None,
    ) -> np.ndarray:
        """Evaluate a household function on the (n_a, n_b, n_s) state space (or flattened for finite-horizon)."""
        na, nb, ns = self.n_a, self.n_b, self.n_s
        a_grid, b_grid, s_grid = self.a_grid, self.b_grid, self.s_grid

        cur_a = a_grid[:, None, None]
        cur_b = b_grid[None, :, None]
        cur_s = s_grid[None, None, :]

        if isinstance(sol, TwoAssetLifeCycleSolution):
            j_idx = int(0 if age is None else age)
            ap = sol.aprime[j_idx]
            bp = sol.bprime[j_idx]
            val = self._call(fn, ap, bp, cur_a, cur_b, cur_s, params, age=j_idx)
            arr_3d = np.broadcast_to(np.asarray(val, dtype=float), (na, nb, ns)).copy()
            if self.illiquid_idx == 0:
                return arr_3d.reshape(na * nb, ns)
            return np.transpose(arr_3d, (1, 0, 2)).reshape(nb * na, ns)

        ap = sol.aprime
        bp = sol.bprime
        val = self._call(fn, ap, bp, cur_a, cur_b, cur_s, params, age=None)
        return np.broadcast_to(np.asarray(val, dtype=float), (na, nb, ns)).copy()

    def policy_values(
        self,
        expr: str,
        sol: TwoAssetHouseholdSolution | TwoAssetLifeCycleSolution,
        params: dict[str, Any],
    ) -> np.ndarray:
        """Evaluate any named policy or expression on the state grid."""
        allowed = set(self.comp.state_names) | set(self.comp.shock_names)
        node = parse(expr, allowed, functions=self.comp.model._functions)
        fn = self.comp._household_function("_dp_two_asset_policy", node)
        if isinstance(sol, TwoAssetLifeCycleSolution):
            return np.stack([self.evaluate(fn, sol, params, age=j) for j in range(sol.horizon)])
        return self.evaluate(fn, sol, params)
