"""Finite lives with wage risk, endogenous hours and irreversible pension claiming.

A cohort faces fixed prices and policy schedules. Its age profiles follow from
the policy functions by exact probability propagation on the asset grid.
There is no annuity market or bequest motive. Unclaimed pensions have no
resale value. Any fiscal gap is financed outside the household problem.
"""
from __future__ import annotations
from puremacro.core.results import _TabularResultMixin

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from puremacro._quality import SolutionQuality

from ._expr import ModelSpecError
from ._labor import _allocation
from ._saving import continuous_step, levels
from .modfile import _IDENT, _Numbers, _assignment, _read_source, _statements
from .olg import _integer, _number

__all__ = ["LifeCycleModel", "LifeCycleSolution", "load_lifecycle"]


def _vector(x, name, size=None, *, broadcast=False):
    if broadcast and np.ndim(x) == 0:
        x = [x] * size
    if np.ndim(x) != 1 or not len(x) or (size is not None and len(x) != size):
        raise ModelSpecError(f"{name} must be a nonempty vector of the required length")
    return tuple(_number(v, name) for v in x)


@dataclass(frozen=True)
class LifeCycleModel:
    """Preferences, exogenous schedules and feasible choices for a single cohort.

    Ages increment by one. Survival ends at zero. Each entry is the conditional
    probability of reaching the next age. At entry all households have the same
    assets and face entry probabilities `initial`. The tax applies only
    to earnings. A pension starts in the claim period at the contemporaneous
    public benefit times the permanent factor associated with the claim age.
    """

    beta: float
    gamma: float
    chi: float
    nu: float
    first_age: int
    eligibility: int
    mandatory: int
    assets: tuple[float, ...]
    initial_assets: float
    productivity: tuple[float, ...]
    transition: tuple[tuple[float, ...], ...]
    initial: tuple[float, ...]
    survival: tuple[float, ...]
    efficiency: tuple[float, ...]
    wage: tuple[float, ...]
    gross_return: tuple[float, ...]
    tax: tuple[float, ...]
    pension: tuple[float, ...]
    claim_factors: tuple[float, ...]
    saving: str = "discrete"

    def __post_init__(self):
        if not isinstance(self.saving, str) or self.saving not in ("discrete", "continuous"):
            raise ModelSpecError("saving must be discrete or continuous")
        for key in ("first_age", "eligibility", "mandatory"):
            object.__setattr__(self, key, _integer(getattr(self, key), key))
        for key in ("beta", "gamma", "chi", "nu", "initial_assets"):
            object.__setattr__(self, key, _number(getattr(self, key), key))
        for key in ("survival", "assets", "productivity"):
            object.__setattr__(self, key, _vector(getattr(self, key), key))
        t, z, a = self.horizon, len(self.productivity), len(self.assets)
        if (not 2 <= t <= 200 or not 0 <= self.first_age <= self.eligibility
                <= self.mandatory < self.first_age + t):
            raise ModelSpecError("require 2–200 ages and first_age <= eligibility <= mandatory <= last age")
        k = self.mandatory - self.eligibility + 1
        states = (k + z) * a
        if (states*t > 2_000_000 or states*a > 4_000_000 or states*a*t > 60_000_000
                or z*z > 250_000 or z*z*a*t > 60_000_000):
            raise ModelSpecError("life-cycle state or action space too large for exhaustive search")
        for key in ("efficiency", "wage", "gross_return", "tax", "pension"):
            object.__setattr__(self, key, _vector(getattr(self, key), key, t, broadcast=True))
        object.__setattr__(self, "claim_factors", _vector(self.claim_factors, "claim_factors", k))
        object.__setattr__(self, "initial", _vector(self.initial, "initial", z))
        if np.ndim(self.transition) != 2 or len(self.transition) != z:
            raise ModelSpecError("transition must be a square matrix over productivity")
        object.__setattr__(self, "transition", tuple(
            _vector(row, "transition", z) for row in self.transition
        ))
        if not 0 < self.beta <= 1 or min(self.gamma, self.chi, self.nu) <= 0:
            raise ModelSpecError("require 0 < beta <= 1 and positive gamma, chi and nu")
        if self.survival[-1] != 0 or not all(0 < s <= 1 for s in self.survival[:-1]):
            raise ModelSpecError("survival must lie in (0,1] before the last age and end at zero")
        if np.prod(self.survival[:-1]) * self.beta**(t-1) == 0:
            raise ModelSpecError("discounted survival underflows at the oldest age")
        if a < 2 or self.assets[0] != 0 or np.any(np.diff(self.assets) <= 0) or self.initial_assets not in self.assets:
            raise ModelSpecError("assets must increase strictly from zero and contain initial_assets")
        if min(self.productivity) <= 0 or len(set(self.productivity)) != z:
            raise ModelSpecError("positive distinct productivity levels required")
        if any(min(p) < 0 or abs(sum(p) - 1) > 1e-13 for p in (self.initial, *self.transition)):
            raise ModelSpecError("initial and each row of transition must be probabilities summing to one")
        if min(self.wage) <= 0 or min(self.gross_return) <= 0 or not 0 <= min(self.tax) <= max(self.tax) < 1:
            raise ModelSpecError("positive wage and gross_return and 0 <= tax < 1 required")
        if min(self.efficiency) < 0 or any(x <= 0 for x in self.efficiency[:self.mandatory-self.first_age]):
            raise ModelSpecError("efficiency must be nonnegative and positive at every possible working age")
        if min(self.pension) < 0 or min(self.pension[self._start:]) <= 0 or min(self.claim_factors) <= 0:
            raise ModelSpecError("require nonnegative pension, positive after eligibility, and positive claim_factors")

    @property
    def horizon(self) -> int:
        """Number of periods, including the terminal age."""
        return len(self.survival)

    @property
    def _start(self):
        return self.eligibility - self.first_age

    @property
    def _shape(self):
        return self.horizon, len(self.productivity) + len(self.claim_factors), len(self.assets)

    def _diagnose(self, add):
        add("cohort", "pass", self.explain())
        add("assets", "pass", f"{len(self.assets)} asset nodes. Check sensitivity to spacing and upper limit.")
        add("prices", "info", "Fixed prices and taxes. Outside financing absorbs the pension deficit.")

    def explain(self) -> str:
        """Describe age labels, earnings states and the irreversible claiming window."""
        return (
            f"Ages {self.first_age}–{self.first_age + self.horizon - 1}, "
            f"{len(self.productivity)} productivity states. Claim at ages "
            f"{self.eligibility}–{self.mandatory}. Continuous hours, {self.saving} savings."
        )

    def solve(self, *, strict: bool = True, saving: str | None = None) -> LifeCycleSolution:
        """Optimize backward and propagate a cohort forward, conditional on survival."""
        if saving is not None:
            return replace(self, saving=saving).solve(strict=strict)
        if not isinstance(strict, bool):
            raise ValueError("strict must be Boolean")
        value, consumption, hours, mass = (np.zeros(self._shape) for _ in range(4))
        retired = np.zeros(self._shape, dtype=bool)
        index = np.zeros(self._shape, dtype=int)
        weight = np.zeros(self._shape)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for t in reversed(range(self.horizon)):
                nxt = value[t+1] if t+1 < self.horizon else np.zeros_like(value[t])
                value[t], consumption[t], hours[t], index[t], retired[t], weight[t] = _step(self, t, nxt)
            # Only the displayed values carry the CRRA normalization. Using
            # them as continuations could discard every relevant utility gap.
            value -= _offsets(self)[:, None, None] * (consumption > 0)
            if not all(np.isfinite(x).all() for x in (consumption, hours, value)):
                raise ArithmeticError("nonfinite household policy or utility")
            mass[0, :len(self.initial), self.assets.index(self.initial_assets)] = self.initial
            for t in range(self.horizon-1):
                mass[t+1] = _forward(self, t, mass[t], index[t], retired[t], weight[t])
        result = LifeCycleSolution(self, value, consumption, hours, index, retired, mass, policy_weight=weight)
        if strict:
            result.validate(strict=True)
        return result


class _Schedules(_Numbers):
    def visit(self, node, *, enums=False):
        # Reject a boolean or numeric string *before* the shared calibration
        # reader materializes a vector and converts each member to a float.
        value = super().visit(node, enums=enums)
        if isinstance(value, (bool, str)):
            raise ModelSpecError("life-cycle schedules require numeric values")
        return value


def load_lifecycle(source: str | Path, *, params: Mapping[str, Any] | None = None) -> LifeCycleModel:
    """Parse a `lifecycle; ... end;` file or text. Resolve overrides before derived inputs.

    Declare and calibrate parameters first. Use `productivity = markov(z, P);`
    inside the block. Use `saving = continuous;` for linear interpolation or omit it for discrete saving. A final `solve;` is optional
    and never triggers computation on load.
    """
    return _read_cohort(source, params, production=False)[0]


def _read_cohort(source, params, *, production):
    technology: dict[str, Any] = {}
    reform: dict[str, Any] = {}
    text, label, _ = _read_source(source)
    items = _statements(text, label)
    names = {f.name for f in fields(LifeCycleModel)} - {"transition"}
    declared: set[str] = set()
    calibration: dict[str, Any] = {}
    overrides = dict(params or {})
    nums = _Schedules(calibration)
    inputs: dict[str, Any] = {}
    phase = "parameters"
    line = 1
    try:
        for row in items:
            s, line = row.text, row.line
            if phase == "parameters":
                if s == "lifecycle":
                    if declared != calibration.keys() or overrides.keys()-declared:
                        raise ModelSpecError("uncalibrated parameter or unknown override")
                    phase = "lifecycle"
                elif re.match(r"parameters\s+", s):
                    for name in s.split()[1:]:
                        if not _IDENT.fullmatch(name) or name in declared or name in {"true", "false"}:
                            raise ModelSpecError(f"invalid or repeated parameter {name}")
                        declared.add(name)
                else:
                    name, expr = _assignment(s)
                    if name not in declared or name in calibration:
                        raise ModelSpecError(f"undeclared or repeated calibration {name}")
                    original = nums.evaluate(expr)
                    value = overrides.get(name, original)
                    if (np.asarray(value).dtype.kind not in "iuf" or
                            any(isinstance(x, (bool, np.bool_)) for x in np.asarray(value, dtype=object).flat)):
                        raise ModelSpecError(f"{name} must be numeric")
                    calibration[name] = nums.checked(value)
            elif phase == "lifecycle":
                if s == "end":
                    phase = "end"
                    continue
                key, expr = _assignment(s)
                if key in inputs or key not in names:
                    raise ModelSpecError(f"unknown or repeated field {key}")
                if key == "saving":
                    inputs[key] = expr
                elif key == "productivity":
                    _, args, kw = nums.call(expr, "markov")
                    if len(args) != 2 or kw:
                        raise ModelSpecError("use productivity = markov(levels, transition)")
                    inputs[key], inputs["transition"] = args
                else:
                    inputs[key] = nums.evaluate(expr)
            elif phase == "end" and production and s == "pension_ge":
                phase = "technology"
            elif phase == "technology":
                if s == "end":
                    phase = "ge_end"
                    continue
                key, expr = _assignment(s)
                if key not in {"alpha", "depreciation", "tfp"} or key in technology:
                    raise ModelSpecError(f"unknown or repeated pension_ge field {key}")
                technology[key] = _number(nums.evaluate(expr), key)
            elif phase == ("ge_end" if production else "end") and s == "solve":
                phase = "solve"
            elif production and phase == "solve" and s == "transition":
                phase = "policy"
            elif phase == "policy":
                if s == "end":
                    from .pension_ge import _Policy
                    if not {"pension", "periods"} <= reform.keys():
                        raise ModelSpecError("transition requires pension and periods")
                    technology["transition_spec"] = _Policy(**reform)
                    phase = "complete"
                    continue
                key, expr = _assignment(s)
                if key not in {"pension", "periods", "protect", "start", "damping", "max_iter",
                               "tol", "tail_tol"} or key in reform:
                    raise ModelSpecError(f"unknown or repeated transition field {key}")
                if key == "protect":
                    if expr not in {"true", "false"}:
                        raise ModelSpecError("protect must be true or false")
                    reform[key] = expr == "true"
                else:
                    reform[key] = nums.evaluate(expr)
            else:
                raise ModelSpecError("only a final solve command may follow lifecycle")
        if production and (phase not in {"ge_end", "solve", "complete"} or
                           not {"alpha", "depreciation"} <= technology.keys()):
            raise ModelSpecError("require pension_ge with alpha and depreciation after lifecycle")
        if phase not in {"end", "ge_end", "solve", "complete"}:
            raise ModelSpecError("declare and close one lifecycle block")
        if missing := names-inputs.keys()-{"saving"}:
            raise ModelSpecError(f"missing lifecycle fields {sorted(missing)}")
        return LifeCycleModel(**inputs), technology
    except (ValueError, TypeError, ArithmeticError) as exc:
        raise ModelSpecError(f"{label}:{line}: {exc}") from exc


def _equivalent(gamma, baseline, candidate):
    exponent = 1-gamma
    # Sum consumption powers and work costs separately. Even when two
    # reported normalized values coincide, the consumption ratio need not.
    base, labor, utility = baseline
    target, new_labor, new_utility = candidate
    if min(base, target) <= 0 or not np.isfinite([base, target, labor, new_labor]).all():
        raise ArithmeticError("unresolved discounted consumption or hours")
    if _near_log(gamma):
        delta = ((new_utility-utility) + (labor-new_labor))/base
        if 1+exponent*delta <= 0:
            raise ValueError("welfare change is outside the attainable utility range")
        log_scale = delta if exponent == 0 else np.log1p(exponent*delta)/exponent
    else:
        match = target + exponent*(labor-new_labor)
        if match <= 0:
            raise ValueError("welfare change is outside the attainable utility range")
        if abs(match-base) < .5*base:
            log_scale = np.log1p((match-base)/base)/exponent
        else:
            log_scale = (np.log(match)-np.log(base))/exponent
    change = np.expm1(log_scale)
    if not np.isfinite(change) or change <= -1:
        raise ArithmeticError("unresolved consumption equivalent")
    return float(change)


def _near_log(gamma):
    # In this range |(1-gamma)*log(c)| < 8 for any positive float64.
    return abs(1-gamma) < .01


def _felicity(c, gamma):
    """Keep the action-dependent power separate from the normalization.

    For large consumption and gamma > 1, expm1 can round to exactly -1.
    Conversely, near logarithmic utility we need expm1 to retain variation
    around zero. The omitted constant is independent of all controls.
    """
    log_c = np.log(c)
    if _near_log(gamma):
        return log_c if gamma == 1 else np.expm1((1-gamma)*log_c)/(1-gamma)
    power = np.exp((1-gamma)*log_c)/(1-gamma)
    if np.any(np.abs(power) < np.finfo(float).tiny) or not np.isfinite(power).all():
        raise ArithmeticError("unresolved CRRA utility. Rescale goods and labor disutility.")
    return power


def _offsets(m):
    """Present value of omitted consumption constants at each age."""
    offsets = np.zeros(m.horizon)
    if not _near_log(m.gamma):
        offsets[-1] = 1/(1-m.gamma)
        for t in range(m.horizon-2, -1, -1):
            offsets[t] = offsets[-1] + m.beta*m.survival[t]*offsets[t+1]
    return offsets


def _step(m, t, nxt):
    """Optimize saving within each regime, then compare work and claiming."""
    if m.saving == "continuous":
        return continuous_step(m, t, nxt)
    z = len(m.productivity)
    age = m.first_age + t
    k = max(0, min(t-m._start+1, len(m.claim_factors)))
    a = np.asarray(m.assets)
    cash = m.gross_return[t]*a[:, None] - a[None, :]
    discount = m.beta*m.survival[t]
    v, c, n = (np.zeros_like(nxt) for _ in range(3))
    j, retired = np.zeros_like(nxt, dtype=int), np.zeros_like(nxt, dtype=bool)

    def select(states, cons, work, feasible, continuation):
        utility = _felicity(cons, m.gamma) - m.chi * work**(1+m.nu)/(1+m.nu)
        objective = np.where(feasible, utility + discount*continuation[:, None, :], -np.inf)
        best = objective.argmax(axis=2)
        i, b = np.indices(best.shape)
        j[states] = best
        v[states] = objective[i, b, best]
        c[states], n[states] = cons[i, b, best], work[i, b, best]

    if k:
        rows = slice(z, z+k)
        benefits = m.pension[t]*np.array(m.claim_factors[:k])
        avail = cash + benefits[:, None, None]
        select(rows, np.where(avail > 0, avail, 1.), np.zeros_like(avail), avail > 0, nxt[rows])
        retired[rows] = True
    if age < m.mandatory:
        wage = m.wage[t]*m.efficiency[t]*(1-m.tax[t])*np.array(m.productivity)
        resources, price = np.broadcast_arrays(cash, wage[:, None, None])
        full = resources + price
        feasible = full > 0
        cons, work = np.ones_like(full), np.zeros_like(full)
        # Very small positive residuals near the feasibility boundary bind the
        # hours cap. Handle them without a subtraction inside an interior solve.
        capped = feasible & (m.chi*np.maximum(full, 0.)**m.gamma <= price)
        cons[capped], work[capped] = full[capped], 1.
        interior = feasible & ~capped
        cons[interior], work[interior] = _allocation(
            resources[interior], price[interior], m.gamma, m.chi, m.nu
        )
        select(slice(0, z), cons, work, feasible, np.array(m.transition) @ nxt[:z])
    if m.eligibility <= age <= m.mandatory:
        # Work on ties. The terminal eligible age requires immediate claiming.
        claim = z + t-m._start
        take = (age == m.mandatory) | (v[claim] > v[:z])
        retired[:z] = take
        for x in (v, c, n, j):
            x[:z] = np.where(take, x[claim], x[:z])
    return v, c, n, j, retired, np.zeros_like(v)


def _forward(m, t, mass, index, retired, weight):
    """Propagate survivor shares exactly. Productivity changes only for workers."""
    z = len(m.productivity)
    out = np.zeros_like(mass)

    def move(rows, weights):
        lower = index[rows].ravel()
        probability = weights.ravel()
        size = mass.shape[1]
        if m.saving == "discrete":
            return np.bincount(lower, weights=probability, minlength=size)
        upper_mass = probability*weight[rows].ravel()
        return (np.bincount(lower, weights=probability-upper_mass, minlength=size)
                + np.bincount(np.minimum(lower+1, size-1), weights=upper_mass, minlength=size))

    for i in range(z):
        staying = move(i, mass[i] * ~retired[i])
        out[:z] += np.asarray(m.transition[i])[:, None] * staying
    for i in range(z, len(mass)):
        out[i] = move(i, mass[i])
    if m._start <= t <= m.mandatory-m.first_age:
        out[z + t-m._start] += move(slice(0, z), mass[:z]*retired[:z])
    return out


@dataclass(frozen=True)
class LifeCycleSolution(SolutionQuality, _TabularResultMixin):
    """Policies and conditional cohort shares indexed by period, state, asset.

    The first Z rows in the state axis are workers before the claim decision.
    The remaining rows represent permanent claim ages in ascending order. On
    the claim date this row is the retirement alternative. Cohort mass enters
    it next period. Inactive cells outside `valid_states` are zero padding.
    """

    model: LifeCycleModel
    value: np.ndarray
    consumption: np.ndarray
    hours: np.ndarray
    policy_index: np.ndarray
    retired: np.ndarray
    distribution: np.ndarray

    # Preserve the previous constructor for a discrete grid solution.
    policy_weight: np.ndarray = field(default_factory=lambda: np.empty(0), kw_only=True)

    def __post_init__(self):
        if (isinstance(self.policy_weight, np.ndarray) and self.policy_weight.size == 0
                and self.model.saving == "discrete"):
            object.__setattr__(self, "policy_weight", np.zeros_like(self.consumption))

    @property
    def saving(self) -> np.ndarray:
        """Saving in goods. policy_index is the left node and policy_weight the right share."""
        return levels(np.asarray(self.model.assets), self.policy_index, self.policy_weight)

    @property
    def valid_states(self) -> np.ndarray:
        """Age and state pairs with defined policy functions."""
        m = self.model
        ages = (m.first_age + np.arange(m.horizon))[:, None]
        return np.column_stack((
            np.repeat(ages <= m.mandatory, len(m.productivity), axis=1),
            ages >= np.arange(m.eligibility, m.mandatory+1)
        ))

    @property
    def expected_value(self) -> float:
        """Expected discounted utility at entry, before observing productivity."""
        m = self.model
        return float(np.dot(m.initial, self.value[0, :len(m.initial), m.assets.index(m.initial_assets)]))

    @property
    def _alive(self):
        return np.cumprod((1., *self.model.survival[:-1]))

    def _flows(self):
        m = self.model
        z = len(m.productivity)
        earnings = np.zeros_like(self.hours)
        earnings[:, :z] = (np.array(m.wage)*m.efficiency)[:, None, None] * (
            np.asarray(m.productivity)[None, :, None]*self.hours[:, :z])
        benefits = np.zeros_like(earnings)
        benefits[:, z:] = np.asarray(m.pension)[:, None, None]*np.asarray(m.claim_factors)[None, :, None]
        for i in range(len(m.claim_factors)):
            t = m._start+i
            benefits[t, :z] = benefits[t, z+i]
        return earnings, benefits*self.retired

    def profile(self) -> pd.DataFrame:
        """Conditional means by age, plus unconditional survival to each age.

        Saving is the level invested at the end of the period. The government
        balance is payroll revenue less pension payments. Exit assets measure
        the expected principal lost to mortality per currently living member.
        """
        m, d = self.model, self.distribution
        z = len(m.productivity)

        def mean(x):
            return np.sum(d*x, axis=(1, 2))

        grid = np.asarray(m.assets)
        saving = mean(self.saving)
        earnings, benefits = self._flows()
        tax = np.asarray(m.tax)*mean(earnings)
        return pd.DataFrame(dict(
            alive=self._alive, claim=(d[:, :z]*self.retired[:, :z]).sum(axis=(1, 2)),
            retired=mean(self.retired), hours=mean(self.hours), assets=mean(grid),
            saving=saving, consumption=mean(self.consumption), earnings=mean(earnings),
            tax=tax, pension=mean(benefits), balance=tax-mean(benefits),
            exit_assets=(1-np.asarray(m.survival))*saving,
            upper_mass=mean((self.policy_index == len(grid)-1)
                            + self.policy_weight*(self.policy_index == len(grid)-2)),
        ), index=pd.RangeIndex(m.first_age, m.first_age+m.horizon, name="age"))

    def consumption_equivalent(self, other: LifeCycleSolution) -> float:
        """Fractional increase of this cohort's consumption matching other utility.

        Keep this solution's hours and claiming policy fixed. Compare only
        cohorts with identical preferences, survival and entry conditions.
        """
        m = self.model
        if any(getattr(m, k) != getattr(other.model, k) for k in (
            "beta", "gamma", "chi", "nu", "survival", "first_age",
            "initial_assets", "initial", "productivity", "transition"
        )):
            raise ValueError("incompatible preferences, survival or entry conditions")
        weights = self._alive * m.beta**np.arange(m.horizon)
        exponent = 1-m.gamma

        def moments(x):
            c = np.where(x.valid_states[:, :, None], x.consumption, 1.)
            wage_cost = m.chi*x.hours**(1+m.nu)/(1+m.nu)

            def total(values):
                return float(weights @ np.sum(x.distribution*values, axis=(1, 2)))

            return total(c**exponent), total(wage_cost), total(_felicity(c, m.gamma))

        return _equivalent(m.gamma, moments(self), moments(other))

    def _collect(self, audit):
        from ._lifecycle_checks import collect
        collect(self, audit)
