"""Stationary incomplete markets with patience types and private return risk.

Patience and business ownership are permanent. A business owner's entire
asset balance earns the competitive return plus an independent, mean-zero
two-point shock. The shock is realized after saving, before consumption.
These shocks redistribute income and cancel in aggregate. Labor supply and
the earnings process are the same for all groups. No household is sampled.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from puremacro._quality import SolutionQuality
from puremacro.vfi.distribution import lottery_push

from ._expr import ModelSpecError
from .ha import HAModel, _invariant, _prices, _scalar

__all__ = ["RiskEconomy", "RiskEquilibrium"]

_MAX_MASS = 1.e-6
_MAX_WEALTH = 1.e-4


def _vector(values, name):
    if not isinstance(values, (tuple, list, np.ndarray)) or np.ndim(values) != 1 or not len(values):
        raise ModelSpecError(f"{name} must be a nonempty vector")
    return tuple(_scalar(x, name) for x in values)


@dataclass(frozen=True)
class RiskEconomy:
    """Stationary production with exogenous types and a numerical saving ceiling.

    The supplied betas replace the representative beta. When omitted, use
    one type with the original beta. Supply a population weight for each
    patience type. owner_share is the ownership probability within each
    type, a common scalar or a vector in the order of betas. Ownership is
    permanent and entails exposure of the whole balance to return risk.

    return_sd measures dispersion in levels of the annual gross return
    among owners. high_prob is the probability of a high payoff at each
    date, independent of all past states and earnings. All households save
    before learning the next payoff. Invariant wealth is measured as asset
    principal at the start of the period. Only the initial stationary
    technology of model is used, even if it declares an aggregate path.
    """

    model: HAModel
    betas: tuple[float, ...] | None = None
    weights: tuple[float, ...] = (1.,)
    owner_share: float | tuple[float, ...] = 0.
    return_sd: float = 0.
    high_prob: float = .5

    def __post_init__(self):
        m = self.model
        if not isinstance(m, HAModel) or m.alpha is None or m.assets[0] != 0.:
            raise ModelSpecError("require a production economy with a zero borrowing limit")
        b = (m.beta,) if self.betas is None else _vector(self.betas, "betas")
        wt = _vector(self.weights, "weights")
        if len(b) != len(wt) or not all(0 < x < 1 for x in b):
            raise ModelSpecError("require one beta in (0,1) per weight")
        if min(wt) <= 0 or abs(sum(wt)-1.) > 1.e-13:
            raise ModelSpecError("weights must be positive and sum to one")
        object.__setattr__(self, "betas", b)
        object.__setattr__(self, "weights", wt)
        if np.ndim(self.owner_share) == 0:
            share = _scalar(self.owner_share, "owner_share")
            object.__setattr__(self, "owner_share", share)
        else:
            shares = _vector(self.owner_share, "owner_share")
            object.__setattr__(self, "owner_share", shares)
        if len(self._shares) != len(b) or not all(0 <= s <= 1 for s in self._shares):
            raise ModelSpecError("owner_share needs a scalar or one fraction in [0,1] per beta")
        for key in ("return_sd", "high_prob"):
            object.__setattr__(self, key, _scalar(getattr(self, key), key))
        if self.return_sd < 0 or not 0 < self.high_prob < 1:
            raise ModelSpecError("require return_sd >= 0 and high_prob in (0,1)")
        lo, hi = self._bounds
        if not lo < hi < 1/max(b)-1:
            raise ModelSpecError("bracket must be below 1/max(betas)-1")
        if max(self._shares) > 0:
            self._returns(lo, True)
        num = len(m.assets)*len(m.efficiency)
        if num*len(b) > 150_000 or len(b) > 64 or num*len(m.efficiency)*4 > 2_000_000:
            raise ModelSpecError("type and state grids too large for the sparse stationary solve")

    @property
    def _shares(self):
        if isinstance(self.owner_share, tuple):
            return self.owner_share
        return (self.owner_share,)*len(self.weights)

    @property
    def _bounds(self):
        if self.model.bracket is not None:
            return self.model.bracket
        ceiling = 1./max(self.betas)-1.
        delta = self.model.delta
        lo = max(-.5*delta, -.05) if delta > 0 else .01*ceiling
        return lo, ceiling-min(.001, .05*ceiling)

    def _returns(self, r, owner):
        if not owner or self.return_sd == 0.:
            return np.array([1.+r]), np.ones(1)
        p = self.high_prob
        odds = np.sqrt(p/(1.-p))
        gross = 1.+r + self.return_sd*np.array([-odds, 1./odds])
        if (not np.isfinite(gross).all() or min(gross) <= 0. or gross[0] >= gross[1]
                or abs(gross @ [1.-p, p]-(1.+r)) > 1.e-12):
            raise ModelSpecError("private gross payoffs must be positive and resolved throughout the bracket")
        return gross, np.array([1.-p, p])

    def _types(self):
        for i, (b, weight, share) in enumerate(zip(self.betas, self.weights, self._shares)):
            for owner, fraction in ((False, 1.-share), (True, share)):
                if fraction > 0:
                    yield i, b, owner, weight*fraction

    def explain(self) -> str:
        """Describe population composition and the owner payoff process."""
        return (f"Stationary production, {len(self.weights)} patience types, "
                f"owner share {np.dot(self.weights, self._shares):.4%}, "
                f"owner excess returns iid with mean 0 and SD {self.return_sd:g}")

    def match_shares(
        self, *, capital_output: float, owner_share: float, owner_wealth_share: float,
    ) -> RiskEquilibrium:
        """Infer composition for two fixed, distinct betas and verify a fresh GE.

        Supply aggregate capital/output, business prevalence and owners'
        share of aggregate wealth. At these prices each group's problem is
        independent of group size. Blend the two conditional asset means
        separately for owners and nonowners. The implied type weights and
        owner probabilities replace the starting composition. The returned
        equilibrium exposes both in .economy and group masses in .groups.

        This is exact moment matching conditional on the assumed processes.
        It cannot identify the two betas or the dispersion of returns.
        """
        ratio = _scalar(capital_output, "capital_output")
        x = _scalar(owner_share, "owner_share")
        share = _scalar(owner_wealth_share, "owner_wealth_share")
        if not (ratio > 0. and 0. < x < 1. and 0. <= share <= 1.):
            raise ModelSpecError("require positive K/Y, owner_share in (0,1) and owner_wealth_share in [0,1]")
        if self.betas is None or len(self.betas) != 2 or self.betas[0] == self.betas[1]:
            raise ModelSpecError("share recovery requires two distinct betas")
        m = self.model
        assert m.alpha is not None and m.delta is not None
        r = m.alpha/ratio-m.delta
        lo, hi = self._bounds
        if not lo < r < hi:
            raise ValueError("capital_output implies an interest rate outside the stationary bracket")
        wage, demand = _prices(m, m.labor, m.productivity, r)
        mass = np.zeros((2, 2))
        for j, (incidence, fraction) in enumerate(((1.-x, 1.-share), (x, share))):
            gross, prob = self._returns(r, bool(j))
            means = []
            for beta in self.betas:
                _, _, _, _, mu, _ = _solve(m, beta, wage, gross, prob)
                means.append(float(np.sum(m.assets[:, None, None]*mu)))
            gap = means[1]-means[0]
            if abs(gap) < 1.e-8*max(1., *means):
                raise ValueError("type composition is unidentified at the implied prices")
            target = demand*fraction/incidence
            mix = (target-means[0])/gap
            if not 0. <= mix <= 1.:
                label = "owners" if j else "nonowners"
                raise ValueError(f"infeasible mean wealth for {label}: {target:.6g} outside "
                                 f"[{min(means):.6g}, {max(means):.6g}]")
            mass[:, j] = incidence*np.array([1.-mix, mix])
        weights = mass.sum(axis=1)
        if np.min(weights) <= 0.:
            raise ValueError("zero inferred type mass leaves conditional ownership unidentified")
        result = replace(self, weights=tuple(weights), owner_share=tuple(mass[:, 1]/weights)).steady_state()
        labels = ["capital_output", "owner_share", "owner_wealth_share"]
        targets = dict(zip(labels, [ratio, x, share]))
        error = np.abs(result.moments.loc[labels].to_numpy()-[ratio, x, share])
        if not np.isfinite(error).all() or error.max() > min(m.tol, 1.e-8):
            raise RuntimeError("independent equilibrium solve did not reproduce the three targets")
        object.__setattr__(result, "_provenance", dict(operation="match_shares", targets=targets))
        return result

    def steady_state(self) -> RiskEquilibrium:
        """Clear aggregate capital supply and demand under common prices."""
        m = self.model
        labor = m.labor

        def evaluate(r):
            wage, demand = _prices(m, labor, m.productivity, r)
            blocks = {}
            policies = []
            capital = 0.
            for i, b, owner, weight in self._types():
                # Identical beta and payoff laws share the household solve.
                key = (b, owner and self.return_sd > 0.)
                if key not in blocks:
                    gross, prob = self._returns(r, owner)
                    blocks[key] = _solve(m, b, wage, gross, prob)
                group = _Policy(i, b, owner, weight, *blocks[key])
                capital += weight*np.sum(m.assets[:, None, None]*group.distribution)
                policies.append(group)
            return float(capital-demand), tuple(policies)

        lo, hi = self._bounds
        try:
            r = brentq(lambda x: evaluate(x)[0], lo, hi, xtol=1.e-14, maxiter=m.max_iter)
        except ValueError as exc:
            if "different signs" in str(exc):
                raise RuntimeError(f"capital market not bracketed in [{lo:g}, {hi:g}]. "
                                   "Review patience, the price bracket and asset support") from exc
            raise
        _, policies = evaluate(r)
        result = RiskEquilibrium(self, r, policies)
        result._verify()
        return result

    def solve(self) -> RiskEquilibrium:
        """Solve the stationary risk economy."""
        return self.steady_state()


@dataclass(frozen=True)
class _Policy:
    """Arrays are conditional on this group, ordered by asset, earnings, return."""

    type_index: int
    beta: float
    owner: bool
    weight: float
    gross: np.ndarray
    probabilities: np.ndarray
    savings: np.ndarray
    consumption: np.ndarray
    distribution: np.ndarray
    egm_iterations: int


def _chain(m, prob):
    return np.kron(m.P, np.tile(prob, (len(prob), 1)))


def _solve(m, beta, wage, gross, prob):
    """Invert the return-weighted Euler condition on the grid of next balances."""
    a, z = m.assets, m.efficiency
    cash = a[:, None, None]*gross + (wage*z)[None, :, None]
    c = cash
    if not np.isfinite(cash).all() or cash.min() <= 1.e-10:
        raise RuntimeError("unresolved household resources at trial prices")
    for i in range(1, m.egm_max_iter+1):
        # Future gross return multiplies future marginal utility inside
        # the expectation. Current return affects cash only.
        rhs = beta*((c**(-m.gamma) @ (gross*prob)) @ m.P.T)
        endogenous = a[:, None] + rhs**(-1./m.gamma)
        # Interpolate next assets directly. The endpoint clamps impose
        # both bounds in every iteration, also in continuation values.
        saving = np.stack([np.interp(cash[:, j], endogenous[:, j], a)
                           for j in range(len(z))], axis=1)
        new = cash-saving
        error = np.max(abs(new-c))
        c = new
        if error < m.egm_tol:
            break
    else:
        raise RuntimeError("risk household EGM failed to converge")
    if (c.min() <= 1.e-10 or not np.isfinite(endogenous).all()
            or np.any(np.diff(endogenous, axis=0) <= 0)):
        raise RuntimeError("unresolved consumption or nonmonotone endogenous grid")
    block = SimpleNamespace(assets=a, efficiency=np.repeat(z, len(prob)), P=_chain(m, prob))
    mu, _ = _invariant(block, saving.reshape(len(a), -1))
    return gross, prob, saving, c, mu.reshape(c.shape), i


def _diagnostics(m, g):
    a, c, saving, mass = m.assets, g.consumption, g.savings, g.distribution
    rhs = np.zeros_like(c)
    # Independent evaluation at the chosen continuous balance, before
    # lottery projection onto asset nodes for the stationary distribution.
    for j in range(len(m.efficiency)):
        for k, p in enumerate(g.probabilities):
            rhs += (m.P[None, :, j, None]*p*g.gross[k] *
                    np.interp(saving, a, c[:, j, k])**(-m.gamma))
    gap = 1.-g.beta*rhs*c**m.gamma
    lower, upper = saving == 0., saving == a[-1]
    err = abs(np.where(lower, np.minimum(gap, 0.), np.where(upper, np.maximum(gap, 0.), gap)))
    mu = mass.reshape(len(a), -1)
    flow = lottery_push(mu, saving.reshape(mu.shape), a, _chain(m, g.probabilities))
    capital = float(np.sum(a[:, None, None]*mass))
    last = float(mass[-1].sum())
    return dict(type_index=g.type_index, beta=g.beta, owner=g.owner, weight=g.weight,
                capital=capital, consumption=float(np.sum(c*mass)),
                constrained_share=float(mass[lower].sum()), upper_mass=last,
                upper_wealth_share=last*a[-1]/capital if capital else 0.,
                euler_max=float(err.max()), euler_mean=float(np.sum(err*mass)),
                stationarity_error=float(abs(flow-mu).max()), egm_iterations=g.egm_iterations)


def _business(a, owner, other):
    """Conditional inequality and owner shares within pooled wealth quantiles."""
    mass = owner+other
    stats = dict(owner_share=float(owner.sum()), owner_wealth_share=float(owner @ a/(mass @ a)))
    for label, mu in (("owner", owner), ("nonowner", other)):
        wealth = mu @ a
        if wealth > 0.:
            stats[label+"_gini"] = float((a*mu) @ (2*mu.cumsum()-mu-mu.sum())/(wealth*mu.sum()))
    for label, frac in (("top10", .1), ("top1", .01)):
        take = np.clip(frac-np.r_[0., np.cumsum(mass[::-1][:-1])], 0., mass[::-1])[::-1]
        own = take*np.divide(owner, mass, out=np.zeros_like(mass), where=mass > 0.)
        stats["owner_fraction_"+label] = float(own.sum()/frac)
        stats["owner_wealth_share_"+label] = float(own @ a/(take @ a))
    return pd.Series(stats, name="fitted")


@dataclass(frozen=True)
class RiskEquilibrium(SolutionQuality):
    """Stationary solution. Group rows and policies are in matching order.

    Each policy contains its population weight and conditional distribution
    indexed by asset, earnings and realized return. Assets are incoming
    principal before receiving today's payoff. Saving is continuous. The
    lottery for transport to the next grid preserves mean saving exactly.
    """

    economy: RiskEconomy
    r: float
    policies: tuple[_Policy, ...] = field(repr=False)

    @property
    def distribution(self) -> np.ndarray:
        """Pooled probability by asset and earnings level."""
        return np.sum([g.weight*g.distribution.sum(axis=2) for g in self.policies], axis=0)

    @property
    def K(self) -> float:
        """Aggregate asset supply per household."""
        return float(self.economy.model.assets @ self.distribution.sum(axis=1))

    @property
    def L(self) -> float:
        """Aggregate efficiency units per household."""
        return self.economy.model.labor

    @property
    def w(self) -> float:
        """Wage per efficiency unit."""
        m = self.economy.model
        return float(_prices(m, self.L, m.productivity, self.r)[0])

    @property
    def C(self) -> float:
        """Population mean consumption."""
        return float(sum(g.weight*np.sum(g.consumption*g.distribution) for g in self.policies))

    @property
    def Y(self) -> float:
        """Output at realized capital supply."""
        m = self.economy.model
        assert m.alpha is not None
        return float(m.productivity*self.K**m.alpha*self.L**(1.-m.alpha))

    @property
    def residual(self) -> float:
        """Absolute excess supply of capital."""
        m = self.economy.model
        return float(abs(self.K-_prices(m, self.L, m.productivity, self.r)[1]))

    @property
    def resource_residual(self) -> float:
        """Output less consumption and depreciation."""
        delta = self.economy.model.delta
        assert delta is not None
        return self.Y-self.C-delta*self.K

    @property
    def groups(self) -> pd.DataFrame:
        """Conditional means by patience and ownership. Wealth shares sum to one."""
        table = pd.DataFrame([_diagnostics(self.economy.model, g) for g in self.policies])
        table["wealth_share"] = table.weight*table.capital/self.K
        return table

    @property
    def stationarity_error(self) -> float:
        """Largest conditional mass balance discrepancy."""
        return float(self.groups.stationarity_error.max())

    @property
    def euler_max(self) -> float:
        """Largest Euler violation across states including both corners."""
        return float(self.groups.euler_max.max())

    @property
    def moments(self) -> pd.Series:
        """Pooled and business moments, omitting group Ginis for zero total wealth."""
        from .ha_estimation import _moments

        a = self.economy.model.assets
        masses = np.zeros((2, len(a)))
        for g in self.policies:
            masses[int(g.owner)] += g.weight*g.distribution.sum(axis=(1, 2))
        return pd.concat([_moments(self.economy.model, self), _business(a, masses[1], masses[0])])

    def summary(self) -> str:
        """Show market prices, wealth concentration and conditional diagnostics."""
        return (f"{self.economy.explain()}\nr={self.r:.6g}, w={self.w:.6g}, "
                f"K={self.K:.6g}, Y={self.Y:.6g}\n{self.moments.to_string()}\n"
                f"{self.groups.to_string(index=False)}")

    def _verify(self):
        # Solving and subsequent report validation use the same checks.
        from puremacro._quality import _Audit
        audit = _Audit({}, {})
        self._collect(audit)
        for check in audit.checks:
            if check.status == "fail":
                raise RuntimeError(f"{check.code}: {check.detail} ({check.value})")

    def _collect(self, audit):
        e = self.economy
        m = e.model
        a, z = m.assets, m.efficiency
        lo, hi = e._bounds
        types = list(e._types())
        valid = lo <= self.r <= hi and len(types) == len(self.policies)
        for typ, g in zip(types, self.policies):
            if not valid:
                break
            gross, prob = e._returns(self.r, typ[2])
            shape = len(a), len(z), len(gross)
            valid = ((g.type_index, g.beta, g.owner, g.weight) == typ
                     and np.array_equal(gross, g.gross) and np.array_equal(prob, g.probabilities)
                     and all(x.shape == shape and np.isfinite(x).all()
                             for x in (g.distribution, g.savings, g.consumption))
                     and g.distribution.min() >= 0 and g.consumption.min() > 1.e-10
                     and g.savings.min() >= 0 and g.savings.max() <= a[-1]
                     and 1 <= g.egm_iterations <= m.egm_max_iter)
        audit.flag("domain", valid, "Types, weights, payoff laws and allocation domains")
        if not valid:
            return
        audit.error("mass", [g.distribution.sum()-1. for g in self.policies],
                    1.e-12, "Conditional probability in each permanent group")
        audit.error("budget", [abs(g.consumption+g.savings-g.gross*a[:, None, None]
                                   -self.w*z[None, :, None]).max() for g in self.policies],
                    max(m.tol, 1.e-10), "Household budgets at realized gross returns")
        audit.error("returns", [np.sum(g.distribution*a[:, None, None]*(g.gross-(1.+self.r)))
                                for g in self.policies], 1.e-9,
                    "Mean excess capital income in each permanent group")
        if not np.isfinite(self.K) or self.K <= 0.:
            audit.flag("capital", False, "Aggregate asset holdings must be positive")
            return
        table = self.groups
        audit.error("stationarity", table.stationarity_error, 1.e-10, "Conditional probability flow")
        audit.error("euler", table.euler_max, m.euler_tol, "Euler and corner violations. Refine the asset grid.")
        audit.error("upper_mass", table.upper_mass, _MAX_MASS,
                    "Conditional mass at the asset ceiling. Increase the asset maximum.")
        audit.error("upper_wealth", table.upper_wealth_share, _MAX_WEALTH,
                    "Conditional wealth at the asset ceiling. Increase the asset maximum.")
        audit.error("capital", self.residual, m.tol, "Stationary capital market clearing")
        audit.error("goods", self.resource_residual, max(m.tol, 1.e-9), "Output net of consumption and depreciation")
        audit.metadata.update(
            risk_design=dict(betas=e.betas, weights=e.weights, owner_share=e._shares,
                             return_sd=e.return_sd, high_prob=e.high_prob, gamma=m.gamma,
                             alpha=m.alpha, delta=m.delta, productivity=m.productivity,
                             asset_nodes=len(a), asset_ceiling=a[-1], earnings_levels=z),
            risk_groups=table.to_dict("records"),
        )
        if audit.metadata.get("operation") == "match_shares":
            targets = pd.Series(audit.metadata["targets"])
            gaps = self.moments.loc[targets.index]-targets
            audit.error("matching", gaps, min(m.tol, 1.e-8), "Recomputed composition targets",
                        labels=targets.index.__getitem__)
        audit.add("scope", "info", "Permanent ownership, iid mean-zero private returns, finite asset grid.")
