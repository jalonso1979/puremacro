> 🇬🇧 English · 🇪🇸 [Español](es/two_asset_transition.md)

# Who spends when public debt rises for one period?

[Download the notebook](tutorials/two_asset_transition.ipynb) · [Dynamic model guide](dynamic_models.md)

A government issues short bonds today and repays them next period. How much of the initial rise in consumption comes from households that entered the period with no liquid assets? Compare this experiment with a temporary tightening of the interest rate rule. Both experiments are theoretical. The solver propagates probability mass directly without sampling households or shock histories.

## 1. Start from two cleared markets

Follow [the stationary exercise](dp_two_asset_economy.md) for the budget, adjustment costs and market values. Install this checkout with `python -m pip install -e . matplotlib`. Adding a `hank_policy` block specifies the macroeconomic closure while retaining the declared quantities of bonds and consols. The equations in this block are a PureMacro extension.

```python
from importlib.resources import files
from pathlib import Path

import numpy as np
import puremacro as pm

source = Path(str(files("puremacro.dp").joinpath("_examples/two_asset_hank.mod")))
print(source.read_text())
model = pm.load(source)
print(model.diagnose(strict=True))
ss = model.steady_state()
print(ss.levels.round(6))
```

The initial return and consol price clear both markets. Output equals common hours. A flexible union sets the real wage, and firms face a cost of changing prices. The steady state wage is \(1/\mu\), where \(\mu\) is `markup`. We calibrate labor disutility to reproduce initial output. In `ss.levels` the inherited field `w` denotes disposable income per efficiency unit. Transition tables call that quantity `income` and use `wage` for the real wage.

## 2. Announce an entire policy path at date zero

`monetary` is the additive deviation in the nominal rule, in decimal rates per model period. `debt` is the change in the **outstanding end-of-period stock** from its stationary level, in goods. Omitted instruments stay at baseline. The intervention below is either 10 basis points on the rule or 0.001 units of additional debt. Endogenous inflation changes the realized policy rate response.

\[
 i_t=\bar r_b+\phi\pi_t+\epsilon_t,\qquad
 1+r_{b,t}=\frac{1+i_{t-1}}{1+\pi_t},\qquad
 1+r_{a,t}=\frac{q_t+\kappa_c}{q_{t-1}}.
\]

Here \(\kappa_c\) is the real coupon. Initial returns use the inherited nominal rate and consol valuation. Taxes finance net redemptions and coupons, so \(Tax_t=(1+r_{b,t})B_{t-1}-B_t+\kappa_c U\). Higher debt today temporarily reduces taxes. A return to the initial stock repays the extra debt.

```python
T = 24
J = ss.jacobian(periods=T)
print(J.outputs, J.condition_number)
print(J.matrix("C", "monetary")[:3, :3])
pulse = np.zeros(T)
pulse[0] = .001
policy = {"monetary": pulse}
linear = J.apply(paths=policy)
neutral = J.transition(paths={"monetary": np.zeros(T)})
tight = J.transition(paths=policy)
issue = J.transition(paths={"debt": pulse})
for case in (tight, issue):
    changes = case.levels - neutral.levels
    print(changes[["nominal", "r_b", "q", "Tax", "C", "Y"]].head())
    print(case.residual_history)
print(linear.C.iloc[0], (tight.levels.C - neutral.levels.C).iloc[0])
```

`J.matrix("C", "monetary")[t, s]` measures the response at date \(t\) to a unit change implemented at \(s\), known from date zero. Entries above the diagonal capture anticipation. The solver combines household sequence derivatives with pricing, labor, bond and consol market equations. `apply` reports first-order changes. `transition` uses the Jacobian as a starting point, solves household choices backward and transports mass forward until markets clear. Its table reports **levels**. Subtracting the neutral path also cancels small numerical drift from the stationary iteration.

With 36 nodes per asset, consumption falls by about 0.071% on impact under tightening and rises by about 0.049% under issuance. Use `model.transition(periods=T, paths=policy)` for a single experiment, or reuse `J` as above.

## 3. Keep cohort membership fixed

The two contributions include each group’s population weight. Their sum equals aggregate consumption. Compare a group’s percentage change with its contribution to the change in the total. Keep the date-zero labels even if households later buy bonds.

```python
for case in (tight, issue):
    impact = case.levels.iloc[0]
    change = impact - neutral.levels.iloc[0]
    np.testing.assert_allclose(change.C_zero + change.C_positive, change.C, atol=1.e-12)
    print("mass", impact.mass_zero)
    for key in ("C_zero", "C_positive"):
        print(key, 100 * change[key] / neutral.levels[key].iloc[0], "%")
    print("C_zero / ΔC", change.C_zero / change.C)
```

Roughly 43% of initial mass has zero liquid wealth. This group accounts for about 93% of the initial consumption increase under temporary issuance. It includes owners of illiquid assets. Neither the group nor the response is measured in a survey. Mass at a grid boundary can move with resolution.

## 4. Check the horizon and the grid

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
for path, label in [(tight, "monetary"), (issue, "debt")]:
    change = path.levels.C / neutral.levels.C - 1
    ax.plot(change.index[:9], 100 * change.iloc[:9], "o-", label=label)
ax.axhline(0, color=".5", lw=.8)
ax.set(xlabel="t", ylabel="ΔC (%)")
ax.legend()
plt.show()

for path in (tight, issue):
    report = path.validate(strict=True, tolerances={"continuation_gap": 1.e-6,
                                                  "distribution_tv": 1.e-4})
    print(report.metadata["boundary"])
    print(path.diagnostics[["kkt", "budget", "mass_error"]].max())
    print(path.continuation[["liquid_gap", "illiquid_gap"]])
```

The last equilibrium date is \(T-1\). At date \(T\), the solver pins inflation, output, wages and the consol price to baseline, includes final redemptions and capital gains and uses stationary marginal values one period later. `continuation` reports this extra date separately. Its markets are unconstrained. `continuation_gap` measures the largest scaled market residual there and `distribution_tv` the total variation distance of the incoming distribution from stationarity. The checks are informational unless you supply thresholds.

Try eight dates and then 48. Inspect the boundary before accepting early responses. For the debt experiment with eight dates the distribution distance is around 0.00135, which fails the stated tolerance. Repeat with `pm.load(source, params={"nodes": 56})`. Consumption, holdings and cohort membership can converge at different speeds.

## Equations and limits

Write \(M_t=E_t[z c_t^{-\gamma}]/\bar z\), a cross-sectional mean. With Frisch elasticity \(\nu\), the union condition is \(w_t M_t/(\bar w\bar M)=(Y_t/\bar Y)^{1/\nu}\). Let \(p_t=\log(1+\pi_t)\). Here `kappa` is the pricing slope \(k\). The pricing equation and real adjustment cost are

\[
 p_t=k(w_t-\bar w)+\frac{Y_{t+1}p_{t+1}}{Y_t(1+r_{b,t+1})},\qquad
 \mathrm{adj}_t=\frac{\mu Y_t p_t^2}{2k(\mu-1)}.
\]

Disposable income per efficiency unit is \((Y_t-\mathrm{adj}_t-Tax_t)/\bar z\). Consumption, portfolio costs and price adjustment exhaust output. The solution is a local perfect-foresight equilibrium with temporary interventions. It does not establish global uniqueness, welfare or responses to persistent aggregate uncertainty. Large paths can leave the feasible region. The solver rejects failed clearance, consumption floors, numerical upper policy bounds and excessive grid-node Euler errors.
