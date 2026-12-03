> 🇬🇧 English · 🇪🇸 [Español](es/var_scenarios.md)

# VAR Conditional Forecasts & Structural Scenarios

`puremacro.var.scenario` implements Gaussian conditional forecasting
(Waggoner & Zha, 1999) and structural scenario analysis (Antolín-Díaz,
Petrella & Rubio-Ramírez, 2021, *Journal of Monetary Economics*) on top of any
estimated `VarEstimateResult` from `puremacro.var.estimate.estimate_var`
(`fit_var`).

The examples run offline using simulated data and a bundled US monthly panel. Execute the
code blocks in order inside a Python session.

---

## 1. Econometric Framework

Consider an $n$-variable reduced-form $\text{VAR}(p)$ estimated on sample data
up to period $T$:

$$y_t = c + \sum_{l=1}^p A_l y_{t-l} + u_t, \qquad u_t = B_0 \varepsilon_t, \quad \varepsilon_t \sim \mathcal{N}(0, I_n)$$

Stacking the $H$-step-ahead future observables
$y = (y_{T+1}', \dots, y_{T+H}')' \in \mathbb{R}^{nH}$ and structural shocks
$\varepsilon = (\varepsilon_{T+1}', \dots, \varepsilon_{T+H}')' \in \mathbb{R}^{nH}$ gives:

$$y = \mu + M \varepsilon$$

where $\mu$ is the unconditional baseline forecast (`var_forecast`) and $M$ is
the block lower-triangular matrix whose $(h, s)$ block ($1 \le s \le h \le H$) is
$\Phi_{h-s} B_0$, with Wold moving-average matrices $\Phi_0 = I_n$ and
$\Phi_k = \sum_{j=1}^{\min(k, p)} \Phi_{k-j} A_j$.

### 1.1 Hard Conditions & Minimum-Norm Shock Inversion

Let the rows of $S \in \mathbb{R}^{k \times nH}$ select individual coordinates or weight several dates and variables. The hard conditions $S y = f$ imply

$$R \varepsilon = r, \qquad R := S M, \quad r := f - S \mu$$

Partitioning future shock entries into pinned shock paths $P$, free driving
shocks $F$, and non-driving shocks $N$ yields $R_F \varepsilon_F = \tilde{r}$
with $\tilde{r} = r - R_P \bar{\varepsilon}_P$. When $R_F$ has full row rank,
the minimum-norm conditional shock expectation is (Waggoner & Zha, 1999):

$$\varepsilon_F^* = R_F'(R_F R_F')^{-1} \tilde{r}, \qquad \varepsilon_N^* = 0$$

and the conditional forecast mean is $\mathbb{E}[y \mid S y = f] = \mu + M \varepsilon^*$.

### 1.2 Conditional Covariance & Driving vs. Non-Driving Shocks

- **All shocks free (`free_shocks=None`):** the conditional covariance is the
  exact Gaussian Schur complement:
  $$\operatorname{Cov}(y \mid S y = f) = M \big(I_{nH} - R'(RR')^{-1} R\big) M'$$
  which is invariant to orthogonal rotations $B_0 \mapsto B_0 Q$.
- **Subset of driving shocks (`free_shocks=...`):** under Antolín-Díaz,
  Petrella & Rubio-Ramírez (2021) (`non_driving="unconditional"`, default),
  non-driving shocks retain their unconditional $\mathcal{N}(0, I_N)$
  distribution while driving shocks adjust by $-R_F^+ R_N \varepsilon_N$ to
  enforce $S y = f$, yielding:
  $$\operatorname{Cov}(y \mid S y = f, \text{APR}) = M_F (I_F - R_F^+ R_F) M_F' + (M_N - M_F R_F^+ R_N)(M_N - M_F R_F^+ R_N)'$$
  Pass `non_driving="zero"` if you want non-driving shocks pinned
  deterministically to zero in variance as well.

### 1.3 Plausibility / Modesty Diagnostics

To measure whether a scenario requires historically extreme shocks (Leeper &
Zha, 2003; Antolín-Díaz, Petrella & Rubio-Ramírez, 2021),
`ConditionalForecastResult.modesty` reports:

- `kl_divergence`: the relative entropy of the mean-tilted shock distribution
  $\mathcal{N}(\varepsilon^*, I_{nH})$ against the unconditional
  $\mathcal{N}(0, I_{nH})$:
  $$D_{\mathrm{KL}}\big(\mathcal{N}(\varepsilon^*, I_{nH}) \,\big\|\, \mathcal{N}(0, I_{nH})\big) = \frac{1}{2} \|\varepsilon^*\|_2^2$$
- `q`: the Antolín-Díaz, Petrella & Rubio-Ramírez (2021) / McCulloch (1989)
  binomial calibration solving
  $D_{\mathrm{KL}}(\mathcal{B}(nH, 0.5) \parallel \mathcal{B}(nH, q)) = \mathrm{KL}$:
  $$q = \frac{1}{2}\left(1 + \sqrt{1 - \exp\!\left(-\frac{2 \, \mathrm{KL}}{n H}\right)}\right) \in [0.5, 1.0]$$
  where $q = 0.5$ indicates a forecast indistinguishable from the unconditional
  baseline and $q \to 1$ warns of an extreme, implausible shock sequence.

### 1.4 Rank & Feasibility Checks

Before inverting $R_F$, `conditional_forecast` and `structural_scenario` inspect
the singular values of $R_F$ and the projection residual. They **never** fall
back silently to least squares:

An `exact` solution has full row rank. A `rank_deficient` solution satisfies redundant, consistent conditions. In 7.0.0rc1, `infeasible` also covers cases where the chosen driving shocks can match the target mean but cannot offset every realization of the non-driving shocks. Read `condition_residual` for the maximum mean error and `non_driving_residual` for the largest remaining loading on a one-standard-deviation non-driving shock. Both use the original restriction units.

For example, two restrictions that set the same rate to 1% and 2% are infeasible regardless of the shock needed to meet a separate GDP target. If the equations are consistent but floating-point arithmetic cannot reproduce the path to the required precision, the solver raises `ValueError`.

---

## 2. Quickstart: Unconditional & Conditional Forecasts

```python
import numpy as np
import pandas as pd
from puremacro.var.estimate import estimate_var
from puremacro.var.scenario import (
    var_forecast,
    conditional_forecast,
    structural_scenario,
)

# 1. Simulate a stationary 3-variable VAR(2): GDP, inflation, policy rate
rng = np.random.default_rng(42)
T, n = 220, 3
A1 = np.array([[0.55, 0.10, -0.08], [0.08, 0.50, -0.04], [0.12, 0.20, 0.60]])
A2 = np.array([[-0.10, 0.02, 0.01], [0.02, -0.08, -0.02], [-0.04, 0.03, 0.08]])
c = np.array([0.4, 0.2, 0.5])
Sigma = np.array([[0.8, 0.2, -0.1], [0.2, 0.5, 0.15], [-0.1, 0.15, 0.7]])
L = np.linalg.cholesky(Sigma)

Y = np.zeros((T, n))
for t in range(2, T):
    Y[t] = c + A1 @ Y[t - 1] + A2 @ Y[t - 2] + L @ rng.standard_normal(n)

df = pd.DataFrame(Y, columns=["gdp", "cpi", "rate"])
fit = estimate_var(df, p=2)

# 2. Unconditional baseline forecast
unc = var_forecast(fit, df, horizon=6)
print(unc.round(3))

# 3. Conditional forecast: hold policy rate at 2.0 for 3 quarters
cond = conditional_forecast(
    fit,
    df,
    horizon=6,
    conditions={("rate", 1): 2.0, ("rate", 2): 2.0, ("rate", 3): 2.0},
    bands=(0.68, 0.90),
)
print(cond.summary())
```

---

## 3. Structural Scenarios with Identified Shocks

To attribute a conditional path strictly to specific structural shocks—or pin
explicit shock paths—use `structural_scenario`:

```python
# Cholesky structural impact matrix (ordered gdp -> cpi -> rate)
B0 = np.linalg.cholesky(fit.Sigma)

# Scenario A: Achieve the rate path solely via monetary policy ("rate") shocks
scen_mp = structural_scenario(
    fit,
    df,
    horizon=6,
    conditions={("rate", 1): 2.0, ("rate", 2): 2.0, ("rate", 3): 2.0},
    B0=B0,
    free_shocks=["rate"],
)
print("MP scenario KL:", round(scen_mp.modesty["kl_divergence"], 4),
      "APR q:", round(scen_mp.modesty["q"], 4))

# Scenario B: Combine a pinned 1.5-sd monetary shock at h=1 with an output target
scen_combo = structural_scenario(
    fit,
    df,
    horizon=6,
    conditions={("cpi", 2): float(unc.loc[2, "cpi"] - 0.3)},
    B0=B0,
    free_shocks=["cpi", "gdp"],
    shock_paths={("rate", 1): 1.5},
)
tidy = scen_combo.to_frame()
print(tidy.head(6))
```

## 4. Condition on a quarterly average

In 7.0.0rc1, each `LinearPathCondition` fixes one weighted sum of future observations. Combine these rows with `conditions` in either `conditional_forecast` or `structural_scenario`. Opposite signs define a spread or a change between dates.

How much would knowing the 2020 Q2 average federal funds rate have changed a December 2019 unemployment forecast? Fit a VAR(6) through December, then give it the realized April–June average as additional information. Both rates are in percentage points.

```python
from puremacro.datasets import load_macro_monthly
from puremacro.var import LinearPathCondition, conditional_forecast, fit_var

panel = load_macro_monthly()[["unemployment_rate", "fed_funds"]]
history = panel.loc["1985-01":"2019-12"]
model = fit_var(history, p=6)
target = panel.loc["2020-04":"2020-06", "fed_funds"].mean()
average = LinearPathCondition({("fed_funds", h): 1 / 3 for h in (4, 5, 6)}, target)
scenario = conditional_forecast(model, history, 6, linear_conditions=[average])

assert scenario.status == "exact"
assert np.isclose(scenario.conditional.loc[4:6, "fed_funds"].mean(), target)
print(scenario.unconditional.loc[6, "unemployment_rate"],
      scenario.conditional.loc[6, "unemployment_rate"],
      panel.loc["2020-06", "unemployment_rate"])
```

In the bundled data (420 estimation months), supplying the 0.06% quarterly average raises the June unemployment forecast from 3.80% to 4.11%. Observed unemployment was 11.0%. The model can allocate different rates to each month, including a negative rate in June. This exercise uses revised data and an average supplied in hindsight. Estimating a causal effect of monetary policy would require additional identification assumptions.
