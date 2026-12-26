"""Stationary clearing of liquid bonds and real consols with portfolio adjustment costs.

Use the existing Bellman grammar and two-asset EGM. Households own an
endowment stream. A proportional tax funds interest and coupons. The two
prices adjust to the supplied stocks. The illiquid state is market value.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import root
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import expit, logit

from puremacro._linalg import markov_stationary_gth
from puremacro._quality import SolutionQuality
from puremacro.models.hank_sequence_space import (
    _mass_window_weights, _two_asset_cost, _two_asset_forward,
)

from ._economy_spec import _number
from ._egm_two_asset import TwoAssetEGMPlan
from ._expr import ModelSpecError, crra
from ._results import DPSolution
from .modfile import _assignment, _load, _Numbers, _read_source, _statements
from .portfolio import audit_portfolio

_PRICES = {"r_a", "r_b", "w"}
# Even a very loose absolute tolerance cannot excuse a material shortage.
_RELATIVE_LIMIT = 1e-6
_CLOSURE = {"output", "bonds", "consols", "coupon", "price_guess", "bond_guess"}


def _separate(source):
    """Extract only the market block. Let the DP compiler validate the household."""
    text, label, digest = _read_source(source)
    closure, household = {}, []
    policy: Any = None
    in_policy = False
    solved = False
    in_block = seen = False
    mode = None
    for statement in _statements(text, label):
        item = statement.text
        if solved:
            raise ModelSpecError(f"{label}:{statement.line}: solve must be the final statement")
        if item == "hank_policy":
            if policy is not None or in_block or mode:
                raise ModelSpecError(f"{label}:{statement.line}: duplicate or nested hank_policy")
            policy = {}
            in_policy = True
            continue
        if in_policy:
            assert policy is not None
            if item == "end":
                in_policy = False
            else:
                k, expr = _assignment(item)
                if k not in ("markup", "kappa", "phi", "frisch") or k in policy:
                    raise ModelSpecError(f"{label}:{statement.line}: unexpected or repeated policy field {k}")
                policy[k] = expr
            continue
        if item == "two_asset_economy":
            if seen or mode:
                raise ModelSpecError(f"{label}:{statement.line}: duplicate or nested two_asset_economy")
            seen = in_block = True
            continue
        if in_block:
            if item == "end":
                in_block = False
            else:
                k, expr = _assignment(item)
                if k not in _CLOSURE or k in closure:
                    raise ModelSpecError(f"{label}:{statement.line}: unexpected or repeated field {k}")
                closure[k] = expr
            continue
        if item == "end":
            mode = None
        elif mode is None:
            if re.match(r"bellman\b", item) or item in ("constraints", "aggregates"):
                mode = item
            elif re.search(r"\b(w|r_a|r_b)\b", item):
                raise ModelSpecError("w, r_b and r_a are endogenous and cannot enter a calibration or grid")
            elif not (re.match(r"(parameters|state|exogenous)\s+|solve\s*\(", item)
                      or re.match(r"[A-Za-z]\w*\s*=", item)):
                raise ModelSpecError(f"unsupported two-asset declaration {item!r}")
        if re.match(r"solve\s*\(", item):
            solved = True
        household.append(item)
    if in_policy or (policy is not None and len(policy) != 4):
        raise ModelSpecError("supply markup, kappa, phi and frisch in one complete hank_policy block")
    if not seen or in_block or closure.keys() != _CLOSURE:
        raise ModelSpecError("supply one complete two_asset_economy block with " + ", ".join(sorted(_CLOSURE)))
    # Reserved symbols allow the compiler to check the budget before solving.
    # Every evaluation replaces all three values, including the initial trial.
    prefix = "parameters w r_a r_b; w=1; r_a=0; r_b=0;\n"
    return prefix + ";\n".join(household) + ";", closure, policy, digest


def load_two_asset_economy(
    source: str | Path, *, params: Mapping[str, float] | None = None
) -> TwoAssetEconomy:
    """Validate the exchange economy without solving. Overrides apply before derived inputs."""
    src, fields, policy, digest = _separate(source)
    overrides = {k: _number(v, k) for k, v in (params or {}).items()}
    if _PRICES.intersection(overrides):
        raise ModelSpecError("override declared parameters only. The equilibrium determines prices")
    model, options = _load(src, params=overrides, validate_applicability=False)
    if options.get("method") != "egm" or options.keys() - {
        "method", "tol", "max_iter", "xtol", "max_evals"
    }:
        raise ModelSpecError("use solve(method=egm) with optional tol, max_iter, xtol and max_evals")
    if (model._horizon is not None or model._clear or model._taste is not None
            or len(model._states) != 2 or len(model._shocks) != 1 or model._chosen is None):
        raise ModelSpecError("declare two asset choices and one stationary earnings process")
    p = {k: _number(v, k) for k, v in model._params.items() if k not in _PRICES}
    numbers = _Numbers(p)
    inputs = {k: _number(numbers.evaluate(expr), k) for k, expr in fields.items()}
    if min(v for k, v in inputs.items() if k != "bond_guess") <= 0:
        raise ModelSpecError("output, asset supplies, coupon and initial consol price must be positive")
    if policy is not None:
        policy = {k: _number(numbers.evaluate(expr), k) for k, expr in policy.items()}
        if min(policy["markup"], policy["phi"]) <= 1 or min(policy["frisch"], policy["kappa"]) <= 0:
            raise ModelSpecError("hank_policy requires markup and phi above one, positive frisch and kappa")
        policy = MappingProxyType(policy)
    compiled = model.check()
    n, m = map(len, compiled.state_grids)
    nz = len(compiled.P)
    if n*m*nz > 50_000 or n*m*nz*nz > 1_000_000:
        raise ModelSpecError("portfolio grids too large for sparse stationary clearing")
    if compiled.reward.parameters() & _PRICES:
        raise ModelSpecError("utility curvature must be independent of equilibrium prices and income")
    plan = TwoAssetEGMPlan(compiled)
    if (plan.illiquid_idx != 0 or any(plan.parameter_bindings[k] != k for k in _PRICES)
            or min(n, m) < 3 or plan.a_grid[0] != 0 or plan.b_grid[0] != 0):
        raise ModelSpecError("declare illiquid then liquid grids from zero with ≥3 nodes and use r_a, r_b, w")
    if (np.any(plan.s_grid <= 0) or not np.isfinite(plan.s_grid).all()
            or not np.isfinite(plan.pi_s).all() or np.any(plan.pi_s < 0)
            or not np.allclose(plan.pi_s.sum(axis=1), 1., atol=1e-12, rtol=0.)
            or connected_components(csr_matrix(plan.pi_s), connection="strong")[0] != 1):
        raise ModelSpecError("require strictly positive earnings and one irreducible Markov chain")
    mean_z = float(markov_stationary_gth(plan.pi_s) @ plan.s_grid)
    cap = 1 / compiled.beta - 1
    initial = inputs["coupon"] / inputs["price_guess"]
    minimum = inputs["coupon"] * inputs["consols"] / cap
    if inputs["bonds"] >= plan.b_grid[-1] or minimum >= plan.a_grid[-1]:
        raise ModelSpecError("fixed supplies cannot fit inside the asset grids")
    maximum_bond_rate = (inputs["output"] - inputs["coupon"] * inputs["consols"]) / inputs["bonds"]
    if not (0 < initial < cap and -1 < inputs["bond_guess"] < min(maximum_bond_rate, initial)):
        raise ModelSpecError("initial guesses need positive after-tax income, -1 < r_b < r_a and 0 < r_a < 1/beta-1")
    tol, xtol = options.get("tol", 1e-9), options.get("xtol", 1e-8)
    if max(tol, xtol) >= 1:
        raise ModelSpecError("tol and xtol must lie in (0, 1)")
    return TwoAssetEconomy(
        parameters=MappingProxyType(p), source_sha256=digest, policy=policy, mean_efficiency=mean_z,
        tol=tol, xtol=xtol, max_iter=options.get("max_iter", 2000),
        max_evals=options.get("max_evals", 50), _model=model, **inputs,
    )


@dataclass(frozen=True)
class TwoAssetEconomy:
    """Endowment economy with fixed par bonds and fixed units of real consols."""

    parameters: Mapping[str, float]
    source_sha256: str
    output: float
    bonds: float
    consols: float
    coupon: float
    price_guess: float
    bond_guess: float
    mean_efficiency: float
    tol: float
    xtol: float
    max_iter: int
    max_evals: int
    _model: Any = field(repr=False, compare=False)

    policy: Mapping[str, float] | None = None

    def _require_policy(self):
        if self.policy is None:
            raise ModelSpecError("declare hank_policy before requesting monetary or debt experiments")

    def jacobian(self, *, periods: int):
        """Linearize HANK with the declared bond and consol supplies."""
        self._require_policy()
        return self.steady_state().jacobian(periods=periods)

    def transition(self, *, periods: int, paths: Mapping[str, Any], terminal=None):
        """Solve a temporary announced experiment, with a return to steady policy."""
        self._require_policy()
        if terminal is not None:
            raise ValueError("hank_policy requires a steady continuation, omit terminal")
        return self.jacobian(periods=periods).transition(paths=paths)

    def _diagnose(self, add):
        a, b = self._model._states
        add("portfolio", "pass", f"Structural two-asset EGM budget, {len(a[1])} × {len(b[1])} nodes")
        add("supplies", "pass", f"{self.bonds:g} par bonds and {self.consols:g} real consols")
        add("closure", "info", "Stationary exchange with proportional taxation of endowments")
        add("clearing", "info", "The bond rate and consol price remain to be solved")
        if self.policy is not None:
            add("hank_policy", "pass", "Sticky prices, common hours, monetary and debt paths")

    def explain(self) -> str:
        return (
            f"{self._model.name}. Stationary two-asset exchange economy.\n"
            f"Supply of bonds {self.bonds:g}, consol units {self.consols:g}, coupon {self.coupon:g}.\n"
            f"Endowment {self.output:g}. EGM tolerance {self.tol:g}, market tolerance {self.xtol:g}."
            + (f"\nHANK closure {dict(self.policy)}. Paths are monetary and debt deviations."
               if self.policy is not None else "")
        )

    def solve(self, *, strict: bool = True) -> TwoAssetEquilibrium:
        """Solve the two market equations. By default require all Euler and support checks."""
        return self.steady_state(strict=strict)

    def steady_state(self, *, strict: bool = True) -> TwoAssetEquilibrium:
        """Clear bonds and consols at fixed supplies with deterministic portfolio EGM."""
        if not isinstance(strict, bool):
            raise ValueError("strict must be Boolean")
        compiled = self._model.check()
        plan = TwoAssetEGMPlan(compiled)
        upper = 1 / compiled.beta - 1
        before_interest = self.output - self.coupon * self.consols
        max_rb = before_interest / self.bonds
        start_ra = self.coupon / self.price_guess
        ceiling = min(max_rb, start_ra)
        guess = [logit(start_ra / upper), logit((ceiling - self.bond_guess) / (1 + ceiling))]
        trace = []
        cleared = None

        def residual(point):
            nonlocal cleared
            # Positive consol yield, positive gross bond return, and positive income.
            ra = float(upper * expit(point[0]))
            cap = min(max_rb, ra)
            rb = float(cap - (1 + cap) * expit(point[1]))
            if not (0 < ra < upper and -1 < rb < cap):
                raise RuntimeError("price search reached a boundary. Review supplies and initial guesses")
            q = self.coupon / ra
            wages = (self.output - (rb*self.bonds + self.coupon*self.consols)) / self.mean_efficiency
            values = compiled.param_values()
            values.update(p_w=wages, p_r_a=ra, p_r_b=rb)
            raw = plan.solve_household(
                values, tol=self.tol, max_iter=self.max_iter, sparse_stationary=True
            )
            if not raw.converged:
                raise RuntimeError("two-asset household policy iteration did not converge")
            h = raw.hh_block
            supply = np.array([q * self.consols, self.bonds])
            excess = np.array([h.A_ss, h.B_ss]) - supply
            if np.any(supply <= 0) or not np.isfinite(excess).all():
                raise RuntimeError("invalid supplies or nonfinite excess asset demand")
            trace.append(dict(r_b=rb, q=q, consols=excess[0], bonds=excess[1]))
            if (np.max(np.abs(excess)) <= self.xtol
                    and np.max(np.abs(excess / supply)) <= _RELATIVE_LIMIT
                    and abs(self.output - h.C_ss - h.CHI_ss) <= _RELATIVE_LIMIT * self.output):
                cleared = raw, values, q
                raise _Cleared
            if len(trace) >= self.max_evals:
                raise RuntimeError(f"asset markets failed to clear after {len(trace)} household solves")
            return excess

        # MINPACK can repeat the same point when initializing its finite differences.
        from functools import lru_cache

        @lru_cache(maxsize=8)
        def trial(point):
            return residual(point)

        try:
            result = root(lambda x: trial(tuple(x)).copy(), guess, options={
                "eps": 1e-9, "factor": 0.25, "xtol": min(1e-10, self.xtol), "maxfev": 3*self.max_evals,
            })
        except _Cleared:
            pass
        else:
            raise RuntimeError(f"asset markets failed to clear within {self.xtol:g}. {result.message}")
        assert cleared is not None
        raw, values, q = cleared
        h = raw.hh_block
        aggregates = compiled.aggregate_values(raw, h.D_ss, values) if compiled.aggregates else {}
        hh = DPSolution(compiled, raw, params=values, distribution=h.D_ss,
                        aggregates=aggregates, method="egm")
        levels = pd.Series(dict(
            r_b=raw.r_b, r_a=raw.r_a, q=q, w=raw.w, Y=self.output,
            Tax=raw.r_b*self.bonds + self.coupon*self.consols,
            A=h.A_ss, B=h.B_ss, C=h.C_ss, CHI=h.CHI_ss,
        ))
        equilibrium = TwoAssetEquilibrium(levels, hh, pd.DataFrame(trace), self)
        object.__setattr__(equilibrium, "_provenance", dict(
            source_hashes={"model": self.source_sha256}, calibration=dict(self.parameters),
            settings=dict(tol=self.tol, xtol=self.xtol, max_iter=self.max_iter, max_evals=self.max_evals),
        ))
        report = equilibrium.validate()
        if strict or any(c.status == "fail" and c.code not in ("euler", "upper_grid") for c in report.checks):
            report.require()
        return equilibrium


class _Cleared(Exception):
    """Exit the price search only on observed residuals, never just a small step."""


@dataclass(frozen=True)
class TwoAssetEquilibrium(SolutionQuality):
    """Stationary prices, household decision rules and market-clearing history."""

    levels: pd.Series
    household: DPSolution
    history: pd.DataFrame
    economy: TwoAssetEconomy = field(repr=False, compare=False)

    @property
    def distribution(self) -> np.ndarray:
        """Invariant mass, in illiquid × liquid × efficiency order."""
        return self.household.distribution

    def _collect(self, audit):
        """Reconstruct residuals from the current policies and mass, including after edits."""
        m, lv, hh = self.economy, self.levels, self.household
        sol, d = hh.raw, self.distribution
        plan = TwoAssetEGMPlan(m._model.check())
        a, b, z = plan.a_grid, plan.b_grid, plan.s_grid
        shape = len(a), len(b), len(z)
        arrays = (sol.c, sol.aprime, sol.bprime, sol.chi, sol.d, sol.V, sol.Va, sol.Vb, d)
        if any(not isinstance(x, np.ndarray) or x.shape != shape or x.dtype.kind != "f"
               or not np.isfinite(x).all() for x in arrays):
            audit.flag("domain", False, "Missing, misaligned or nonfinite household arrays")
            return
        ap, bp, c = sol.aprime, sol.bprime, sol.c
        valid = bool(c.min() > 0 and d.min() >= 0 and ap.min() >= 0 and bp.min() >= 0
                     and ap.max() <= a[-1] and bp.max() <= b[-1])
        audit.flag("domain", valid, "Positive consumption, valid asset choices and nonnegative stationary mass")
        if not valid:
            return
        audit.error("mass", d.sum()-1., 1e-10, "Total population mass")
        forward = _two_asset_forward(d, ap, bp, a, b, plan.pi_s)
        audit.error("stationarity", forward-d, 1e-10, "Independent forward probability balance")
        audit.error("upper_mass", [d[-1].sum(), d[:, -1].sum()], 1e-6, "Mass on either upper grid")
        audit.flag("convergence", sol.converged, "EGM and stationary distribution")
        audit.error("iteration", sol.sup_norm, m.tol, "Last EGM policy change")
        p = plan._extract_params(plan.comp.param_values())
        # Sequence derivatives read the backward block. Recheck both copies
        # so a stale cache cannot pass an audit of the public arrays alone.
        block = sol.hh_block
        copies = dict(c_ss=c, a_ss=ap, b_ss=bp, d_ss=sol.d, chi_ss=sol.chi,
                      Va_ss=sol.Va, Vb_ss=sol.Vb, D_ss=d, a_grid=a, b_grid=b,
                      s_grid=z, pi_s=plan.pi_s, w_ss=sol.w, r_a_ss=sol.r_a, r_b_ss=sol.r_b,
                      **{k: p[k] for k in ("beta", "gamma", "a_bar", "chi_0", "chi_1")})
        audit.flag("household_block", all(np.array_equal(getattr(block, k, None), v)
                                          for k, v in copies.items()),
                   "Backward block matches model, household decisions, prices and distribution")
        if block is None:
            return
        ra, rb, q = lv.r_a, lv.r_b, lv.q
        A, B = a[:, None, None], b[None, :, None]
        tax = rb*m.bonds + m.coupon*m.consols
        income = (m.output-tax) / m.mean_efficiency
        audit.flag("prices", bool(-1 < rb < ra and 0 < ra < 1/p["beta"]-1 and q > 0 and income > 0),
                   "Admissible returns, positive consol price and disposable income")
        cost, _, chi_a, _ = _two_asset_cost(ap, A, ra, p["chi_0"], p["chi_1"], p["a_bar"])
        # Evaluate the reported value function under this policy, independently
        # of the EGM marginal recursion. Lambda has one column per current state.
        flow = crra(c, p["gamma"])
        expected = (sol.hh_block.Lambda.T @ sol.V.ravel()).reshape(shape)
        audit.error("valuation", (sol.V - flow - p["beta"] * expected) / np.maximum(1., np.abs(sol.V)),
                    1e-10, "Policy valuation residual scaled by max(1, |V|)")
        marginal = c ** (-p["gamma"])
        audit.error("envelope", [sol.Va/marginal - (1+ra-chi_a), sol.Vb/marginal - (1+rb)],
                    1e-10, "Asset envelope residuals in current-consumption units")
        budget = (1+ra)*A + (1+rb)*B + income*z - ap - bp - cost - c
        audit.error("budget", [budget, cost-sol.chi, ap-(1+ra)*A-sol.d], 1e-10,
                    "Every household budget, cost and net deposit")
        demands = [(d*x).sum() for x in (A, B, ap, bp)]
        supply = np.array([q*m.consols, m.bonds]*2)
        excess = np.array(demands) - supply
        audit.error("market", excess, m.xtol, "Inherited and chosen assets minus fixed supplies at market value")
        audit.error("relative_market", excess / supply, _RELATIVE_LIMIT, "Excess demands as fractions of supply")
        accounting = np.array([m.output-(d*(c+cost)).sum(), q*ra-m.coupon, lv.Tax-tax,
                               lv.w*m.mean_efficiency+lv.Tax-m.output])
        audit.error("accounting", accounting, max(1e-10, m.xtol*(1+abs(ra)+abs(rb))),
                    "Goods, coupon yield and government budget")
        scaled = accounting / [m.output, m.coupon, m.output, m.output]
        audit.error("relative_accounting", np.r_[scaled, (lv.Y-lv.C-lv.CHI) / m.output],
                    _RELATIVE_LIMIT, "Accounting errors as fractions of output or coupon")
        declared = [lv.A, lv.B, lv.C, lv.CHI, lv.Y, lv.r_a, lv.r_b, lv.w]
        computed = [*demands[:2], (d*c).sum(), (d*cost).sum(), m.output, sol.r_a, sol.r_b, sol.w]
        audit.error("levels", np.subtract(declared, computed), 1e-10, "Consistency of reported levels")
        params = plan.comp.param_values()
        params.update(p_w=income, p_r_a=ra, p_r_b=rb)
        audit.flag("calibration", hh.params == params, "Household parameters match the solved prices")
        try:
            nodes = np.array(np.meshgrid(a, b, indexing="ij")).reshape(2, -1).T
            centers = np.array(np.meshgrid((a[1:]+a[:-1])/2, (b[1:]+b[:-1])/2,
                                           indexing="ij")).reshape(2, -1).T
            probes = audit_portfolio(hh, np.vstack([nodes, centers]))
        except (RuntimeError, ValueError, ArithmeticError, KeyError) as exc:
            audit.add("euler", "fail", str(exc))
            return
        audit.error("euler", probes.violation, 0.01,
                    f"Portfolio KKT on all nodes and cell centers ({len(probes)} rows)",
                    labels=lambda i: str(probes.iloc[i, :3].to_dict()))
        audit.flag("upper_grid", not probes.upper_grid.any(), "No tested choice hits a numerical upper bound")
        audit.metadata.update(levels=lv.to_dict(), market_evaluations=len(self.history),
                              scope="stationary exchange, illiquid state in market value")

    def jacobian(self, *, periods: int):
        """Reuse this verified steady state to construct monetary and debt derivatives."""
        from .two_asset_transition import linearize

        self.economy._require_policy()
        return linearize(self, periods)

    def profile(self, groups: int = 5) -> pd.DataFrame:
        """Rank by inherited total financial wealth and split tied mass proportionally.

        Asset and consumption shares use economy-wide denominators. Zero liquid
        balances and the next-period binding fraction use within-group mass.
        """
        if isinstance(groups, bool) or not isinstance(groups, (int, np.integer)) or not 1 <= groups <= 100:
            raise ValueError("groups must be an integer in 1..100")
        d, sol = self.distribution, self.household.raw
        a, b = self.household._c.state_grids
        illiquid, liquid = a[:, None, None], b[None, :, None]
        wealth, ix = np.unique((illiquid + liquid).ravel(), return_inverse=True)
        # Distinct sums of floating-point nodes can represent one wealth
        # level. A relative comparison keeps the zero-wealth atom separate.
        separate = np.diff(wealth) > 8 * np.finfo(float).eps * wealth[1:]
        ix = np.r_[0, separate.cumsum()][ix]
        weights = np.bincount(ix, weights=d.sum(axis=2).ravel())
        total_a, total_b, total_c = [(d*x).sum() for x in (illiquid, liquid, sol.c)]
        rows = []
        for i in range(groups):
            shares = _mass_window_weights(weights, i/groups, (i+1)/groups)
            mass = d * shares[ix].reshape(len(a), len(b), 1)
            n = mass.sum()
            rows.append(dict(
                mass=n, liquid_share=(mass*liquid).sum()/total_b,
                illiquid_share=(mass*illiquid).sum()/total_a,
                consumption_share=(mass*sol.c).sum()/total_c,
                zero_liquid=mass[:, 0, :].sum()/n,
                illiquid_only=mass[1:, 0, :].sum()/n,
                binding_next=mass[sol.bprime <= 1e-12].sum()/n,
            ))
        table = pd.DataFrame(rows, index=pd.RangeIndex(1, groups+1, name="wealth_group"))
        if (not np.isfinite(table.to_numpy()).all() or not np.allclose(table.mass, 1/groups)
                or not np.allclose(table.iloc[:, :4].sum(), 1., rtol=0, atol=1e-10)):
            raise RuntimeError("portfolio group shares do not reconcile")
        return table
