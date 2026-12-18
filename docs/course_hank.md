> 🇬🇧 English · 🇪🇸 [Español](es/course_hank.md)

# 9. Monetary policy with heterogeneous households

[Download the notebook](tutorials/course_hank.ipynb) · [Dynamic model guide](dynamic_models.md)

Does a monetary tightening six times as large reduce output by six times as much? What changes if the policy surprise has the opposite sign? In this lab, solve a one-asset heterogeneous-agent New Keynesian (HANK) model, account for the channels of transmission and check whether a small goods-market residual is enough to trust a transition.

Run the six Python blocks in order. The numbers illustrate a quarterly model. They are conditional on its calibration and carry no empirical claim.

## 1. Solve the household problem and the linear equilibrium

Households face idiosyncratic earnings risk, choose consumption and saving, and cannot borrow. Constant government debt supplies their asset. A proportional tax on labor income finances interest on that debt. Households differ in how much of a marginal cash windfall they spend, their marginal propensity to consume (MPC).

We use log utility, discount factor 0.98, a quarterly steady-state real rate of 1%, 144 asset nodes up to 80, and 100 quarters. These choices are explicit so a later exercise can change patience while holding the grid fixed.

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from puremacro.models.hank_sequence_space import (
    solve_hank_sequence_space, solve_nonlinear_transition,
)
from puremacro.validation import audit_result

T, rho = 100, .7
settings = dict(T=T, beta=.98, gamma=1., r_ss=.01, phi_pi=1.5, kappa=.1,
                n_a=144, a_max=80., shock_magnitude=.0025, shock_rho=rho)
ss = solve_hank_sequence_space(**settings)
assert ss.ss_converged
np.testing.assert_allclose(ss.distribution.sum(), 1., atol=1e-12, rtol=0.)
np.testing.assert_allclose(ss.trans_matrix @ ss.distribution.ravel(),
                           ss.distribution.ravel(), atol=1e-11, rtol=0.)
Y0 = ss.steady_state_consumption
print(Y0, ss.government_debt, ss.tax_rate)
print(ss.steady_state_mpc, ss.mpc_distribution.iloc[[0, -1]])
```

The aggregate MPC is about 0.165. The bottom wealth decile spends about 0.909 out of a marginal unit of cash, compared with 0.037 for the top decile. A change in real returns redistributes resources between asset holders and workers. Its aggregate effect also depends on substitution over time. A cash MPC alone cannot predict the output response.

## 2. Account for the first-order response

Let \(z_t=0.0025(0.7)^t\) be a surprise to the policy rule, announced at date zero together with its subsequent path. The model's inflation and ex-ante real-rate deviations obey

\[
\pi_t=\kappa\,dY_t+\beta\pi_{t+1},\qquad
dr_t=z_t+\phi_\pi\pi_t-\pi_{t+1},\quad \pi_T=0.
\]

The rate \(dr_t\) applies to savings carried from \(t\) to \(t+1\). The return on assets entering date zero is predetermined. With no change in government purchases, \(dY=dC\). Household sequence Jacobians map paths of real rates and output into consumption. Row \(t\), column \(s\) of `jacobian_c_r` measures the response at \(t\) to a rate change at \(s\).

```python
z = .0025 * rho**np.arange(T)
pi_next = np.r_[ss.irf_inflation[1:], 0.]
np.testing.assert_allclose(ss.irf_rate, z + 1.5*ss.irf_inflation - pi_next, atol=1e-12)
channels = pd.DataFrame({
    "shock": ss.jacobian_c_r @ z,
    "income": ss.jacobian_c_y @ ss.irf_output,
    "rate_feedback": ss.jacobian_c_r @ (ss.irf_rate - z),
})
np.testing.assert_allclose(channels.sum(axis=1), ss.irf_output, atol=1e-12)
print(100 * channels.head(4) / Y0)
print(100 * ss.irf_output[0] / Y0)
```

On impact, applying the policy innovation alone through the household rate Jacobian contributes −0.643% of steady-state output. The income response adds −0.095% and endogenous rate feedback offsets +0.304%. Together they give −0.435%. The three entries are additive terms in the same first-order equilibrium. Treating each as a separate policy experiment would miss the feedback.

## 3. Solve nonlinear household transitions and audit them

For a trial output path the solver works backward from a steady-state continuation to find household decisions. It then moves the distribution forward from the initial stationary population. Broyden iterations adjust output to clear goods markets at every date. The household problem is nonlinear while the Phillips curve and rate rule above retain their linear form.

```python
def experiment(bp, horizon=T, model=ss):
    path = solve_nonlinear_transition(
        model, shock_seq=bp/10000 * rho**np.arange(horizon),
        shock_var="monetary", horizon=horizon, tol=1e-10, retain_audit_paths=True,
    )
    assert path.converged
    goods = path.irf_output_nonlinear - path.irf_consumption_nonlinear
    np.testing.assert_allclose(goods, path.residuals, atol=1e-12, rtol=0.)
    assert np.max(abs(goods)) < path.tol
    return path

def checks(path):
    return audit_result(path).to_dataframe().set_index("check")

paths = {bp: experiment(bp) for bp in (25, 150, -150)}
np.testing.assert_allclose(paths[25].linear_path, ss.irf_output, atol=1e-12)
for bp, p in paths.items():
    report = checks(p)
    assert not (report.status == "failed").any()
    print(bp, p.iterations, max(abs(p.residuals)), 10000*p.irf_rate_nonlinear[0])
    print(100*p.linear_path[0]/Y0, 100*p.nonlinear_path[0]/Y0)

watch = ["household_goods_market", "household_euler_kkt", "distribution_transport",
         "upper_boundary_mass", "asset_bounds", "asset_lottery_accounting"]
print(checks(paths[150]).loc[watch, ["value", "tolerance", "status"]])
```

| Policy innovation in quarterly basis points | Linear output change | Nonlinear output change | Nonlinear real-rate change |
|---:|---:|---:|---:|
| +25 | −0.435% | −0.434% | +13.57 bp |
| +150 | −2.609% | −2.581% | +81.84 bp |
| −150 | +2.609% | +2.637% | −80.80 bp |

The innovation enters the rule. Inflation feedback makes the actual real-rate movement smaller in this calibration. The maximum goods residual is below \(10^{-10}\). Retaining household paths permits [additional checks](result_audits_extended.md) of budgets, distribution transport and aggregation. Read every status. A `not_checked` row supplies no evidence for that test.

## 4. Make the approximation error visible

Plot the deviations in levels as percentages of steady-state output. On the right, one basis point of output equals 0.01% of its steady-state level. This unit concerns output, while the legend measures policy innovations in rate basis points.

```python
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
t = np.arange(16)
for (bp, p), color, line in zip(paths.items(), ["#5b677a", "#b5472e", "#00746c"],
                               [":", "-", "--"]):
    style = dict(color=color, ls=line, lw=2, label=f"{bp:+} bp")
    axes[0].plot(t, 100*p.nonlinear_path[t]/Y0, **style)
    axes[1].plot(t, 10000*(p.nonlinear_path[t]-p.linear_path[t])/Y0, **style)
for ax, title in zip(axes, ["Nonlinear output (%)", "Nonlinear minus linear (output bp)"]):
    ax.axhline(0, color="0.65", lw=.7, zorder=0)
    ax.set(title=title, xlabel="Quarters after the surprise", xticks=[0, 4, 8, 12, 15])
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False)
plt.show()
```

The linear response scales exactly with the shock. The nonlinear tightening of 150 basis points reduces output by less than six times the response to 25 basis points. Easing by 150 basis points raises output more than tightening by the same amount lowers it. Both statements describe this model and calibration.

## Exercises and worked solutions

### A. Does extending the horizon matter for the first four years?

Compare the first 16 quarters at horizons of 20, 60, 100 and 160 quarters. Keep the same shock process and terminal convention. Explain why a small residual at 20 quarters cannot answer the question.

**Solution.** Use the maximum absolute difference in output over the common window relative to the longest solution.

```python
long_path = experiment(150, 160)
for horizon in (20, 60, 100):
    p = paths[150] if horizon == 100 else experiment(150, horizon)
    gap = 100 * max(abs(p.nonlinear_path[:16] - long_path.nonlinear_path[:16])) / Y0
    print(horizon, gap, max(abs(p.residuals)))
```

Relative to 160 quarters, the 20-quarter solution differs by about 0.00233 percentage points over the first four years. The 60-quarter difference is about 0.0000022 percentage points. Each solver clears its own finite-horizon equations. The comparison measures sensitivity to the continuation assumption and omitted tail of the shock.

### B. Can the goods market clear while an asset policy leaves the grid?

Change the discount factor to 0.985 while keeping the grid and policy innovation fixed. Inspect the audit before interpreting the response.

**Solution.** Test the upper-grid policy independently of the goods-market equation.

```python
patient = solve_hank_sequence_space(**{**settings, "beta": .985})
assert patient.ss_converged
stress = experiment(150, model=patient)
audit = checks(stress)
print(audit.loc[watch, ["value", "tolerance", "status"]])
print(audit.index[audit.status == "failed"].tolist())
```

With this grid, the stress case clears the goods market but some desired asset choices exceed the grid by about 0.229. The boundary has negligible population mass, so aggregate accounting can look accurate while the policy fails a pointwise feasibility check. Do not use that run to draw conclusions about upper-tail behavior. Test wider and denser grids separately, examine the largest policy violation and the affected mass, and report any remaining failures. Changing patience changes the economic model and cannot repair a numerical failure for a given calibration.

For further work see [sequence-space methods](hank_ssj_and_aggregate_risk.md) and [nonlinear transitions](hank_nonlinear.md). This chapter conditions on a single surprise and its known path. Repeated unanticipated innovations or aggregate uncertainty require a different expectations experiment.
