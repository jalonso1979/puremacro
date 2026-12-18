"""Unexpected pension cut in a three-age, fixed-price economy.

Run `python -m tools.reference_validation.pension_reform` from the source tree.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from puremacro import dp

BETA, R = .96, 1.04
OLD, NEW = .18, .12

HOUSEHOLD = """
parameters beta R wage tax pension start_age T nodes;
beta=.96; R=1.04; wage=1; tax=.36; pension=.18; start_age=1; T=3; nodes=65;
state a=linspace(0,1,nodes);
horizon=T;
survival=full(T,1);
bellman;
    choose a(+1);
    working = (age + start_age < 2);
    income = working*wage*(1-tax) + (1-working)*pension;
    c = R*a + income - a(+1);
    maximize log(c);
end;
constraints; c>0; end;
solve(method=egm);
"""


@dataclass
class Cohort:
    """Remaining life from the announcement or birth, whichever comes later."""

    dates: np.ndarray
    tax: np.ndarray  # Calendar payroll rates. Only the worker pays.
    pension: np.ndarray
    c: np.ndarray
    assets: np.ndarray  # Beginning holdings plus final savings.
    cev_percent: float
    max_c_error: float


def _interior(a0: float, income: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Independent present-value solution, valid with slack saving bounds."""
    j = np.arange(len(income))
    wealth = R * a0 + sum(income / R**j)
    c = wealth * (BETA * R)**j / sum(BETA**j)
    assets = [a0]
    for y, consumption in zip(income, c):
        assets.append(R * assets[-1] + y - consumption)
    if not all(0 < a < 1 for a in assets[1:-1]):
        raise ValueError("The interior benchmark requires slack saving bounds.")
    return c, np.array(assets)


def run_pension_reform(nodes: int = 65) -> dict[str, dict[int, Cohort]]:
    """Solve each rule by birth date. One unit cohort enters every period."""
    # Both existing retirees saved before the announcement under the old rule.
    _, old_assets = _interior(0., np.array([1 - 2 * OLD, OLD, OLD]))
    # Dates 0..4 cover the last remaining payment to the cohort born at t=2.
    t = np.arange(5)
    wage = np.where(t == 0, 1., 1.05)
    result: dict[str, dict[int, Cohort]] = {}
    for rule in ("baseline", "all", "grandfathered"):
        # Each row of this calendar is a chronological age. At t=1 the
        # age-3 retiree alone was already retired when the cut was announced.
        pension = np.zeros((3, len(t)))
        for age in (2, 3):
            birth_dates: np.ndarray = t - age + 1
            protected = (rule == "grandfathered") & (birth_dates < 0)
            keep = (rule == "baseline") | (t == 0) | protected
            pension[age - 1] = np.where(keep, OLD, NEW)
        tax = pension.sum(axis=0) / wage
        np.testing.assert_allclose(wage * tax, pension.sum(axis=0), rtol=0, atol=1e-14)
        if not np.all((tax >= 0) & (tax < 1)):
            raise ValueError("Payroll cannot fund these pensions.")

        result[rule] = {}
        for birth in range(-2, 3):
            dates = np.arange(max(0, birth), birth + 3)
            ages: np.ndarray = dates - birth + 1
            benefits = pension[ages - 1, dates]
            a0 = old_assets[ages[0] - 1]
            n = len(dates)
            sol = dp.solve_mod(HOUSEHOLD, params=dict(
                beta=BETA, R=R, nodes=nodes, T=n, start_age=int(ages[0]),
                wage=wage[dates], tax=tax[dates], pension=benefits,
            ))
            if not isinstance(sol, dp.DPSolution):
                raise TypeError("Expected a fixed-price household solution.")
            # A single deterministic history interpolates the continuous policy
            # at the inherited assets, including holdings between grid points.
            panel = sol.simulate(n_agents=1, init={"a": a0}, record=["c", "a(+1)"])
            np.testing.assert_array_equal(panel.age + ages[0], ages)
            np.testing.assert_array_equal(panel.alive, np.ones((1, n), dtype=bool))
            np.testing.assert_allclose(sol.population_shares(), np.full(n, 1 / n))
            c = panel["c"][0]
            assets = np.r_[a0, panel["a(+1)"][0]]
            income = (ages == 1) * wage[dates] * (1 - tax[dates]) + benefits
            exact, _ = _interior(a0, income)
            if not (np.all(c > 0) and np.all((assets >= 0) & (assets < 1))):
                raise ValueError("Invalid consumption or binding upper asset grid.")
            np.testing.assert_allclose(c + assets[1:], R * assets[:-1] + income,
                                       atol=1e-12, rtol=0)
            np.testing.assert_allclose(assets[-1], 0, atol=1e-12)
            base = c if rule == "baseline" else result["baseline"][birth].c
            gain = np.average(np.log(c / base), weights=BETA**np.arange(n))
            result[rule][birth] = Cohort(dates, tax[dates], benefits, c, assets,
                                         float(100 * np.expm1(gain)), float(max(abs(c - exact))))
    return result


def main() -> None:
    fine = run_pension_reform()
    coarse = run_pension_reform(nodes=17)
    print("rule           payroll tax (%) at dates 0, 1, 2 and later")
    for rule, cohorts in fine.items():
        print(f"{rule:14}", " ".join(f"{100 * rate:8.3f}" for rate in cohorts[0].tax))
    print("rule           birth    CEV (%)    consumption through age 3")
    for rule, cohorts in fine.items():
        for birth, row in cohorts.items():
            print(f"{rule:14} {birth:4d} {row.cev_percent:10.4f}   ",
                  " ".join(f"{c:.6f}" for c in row.c))
    for nodes, paths in [(17, coarse), (65, fine)]:
        error = max(p.max_c_error for rows in paths.values() for p in rows.values())
        print(f"{nodes} nodes, maximum consumption error vs analytical solution {error:.3g}")
    change = max(abs(p.cev_percent - coarse[rule][b].cev_percent)
                 for rule, rows in fine.items() for b, p in rows.items())
    print(f"Maximum CEV change between grids {change:.3g} percentage points")


if __name__ == "__main__":
    main()
