> 🇬🇧 English · 🇪🇸 [Español](es/lp.md)

# Local Projections (LP)

Local Projections (Jordà 2005) estimate impulse response functions by running a sequence of direct predictive regressions for each horizon $h = 0, 1, \dots, H$:

$$y_{t+h} - y_{t-1} = \alpha_h + \beta_h x_t + \gamma_h' w_t + \sum_{l=1}^p \Gamma_{h,l} w_{t-l} + \varepsilon_{t+h}$$

where $x_t$ is a structural shock or policy variable, $w_t$ contains control variables (which enter contemporaneously and with $p$ lags, together with $p$ lags of $y_t$ and $x_t$), and $\beta_h$ traces out the impulse response function at horizon $h$.

In contrast to Structural VARs, which iterate forward a one-step-ahead linear model, Local Projections:
- **Do not compound specification errors** across horizons.
- **Naturally accommodate non-linearities**, asymmetric regimes, and state-dependent effects.
- **Support flexible inference** via Newey-West HAC or Driscoll-Kraay standard errors without requiring stationary companion matrices.

In `puremacro 2.0`, all local projection estimators return a unified **`LPResult`** object that behaves as a pandas DataFrame while exposing one-call plotting (`.plot()`) and publication-grade export methods (`.to_latex()`, `.to_typst()`, `.to_markdown()`).

The code blocks on this page build on each other: run them in order and the whole page executes verbatim.

---

## Quickstart: Single-Series LP-HAC

To estimate impulse responses with Newey-West heteroskedasticity- and autocorrelation-consistent (HAC) standard errors:

```python
import numpy as np
import pandas as pd
from puremacro.lp import lp_hac

# Synthetic dataset: response of output to a policy shock
rng = np.random.default_rng(42)
T = 200
shock = rng.standard_normal(T)
output = np.cumsum(0.6 * shock + 0.4 * rng.standard_normal(T))
df = pd.DataFrame({"gdp": output, "shock": shock})

# Estimate LP up to horizon 12 with 4 lags of controls and 90% CI
res = lp_hac(df, y="gdp", x="shock", horizon=12, lags=4, ci=0.90)

# 1. Print structured summary (with significance flags)
print(res.summary())

# 2. Inspect point estimates and standard errors
print(res[["h", "beta", "se", "lo", "hi"]].head())

# 3. Plot IRF with confidence bands in 1 line
res.plot(title="Response of GDP to Structural Shock")
```

### The `LPResult` Object

The returned `res` is an `LPResult` (subclassing `pd.DataFrame`). You can treat it as a standard DataFrame or use its specialized econometric attributes:

| Property / Method | Description |
|---|---|
| `res.point` | Point estimates $\hat{\beta}_h$ as a NumPy array of shape `(H+1,)` |
| `res.se` | HAC standard errors $\hat{\text{se}}(\hat{\beta}_h)$ of shape `(H+1,)` (all-NaN for band-only estimators such as `lp_quantile`) |
| `res.ci_lower` | Lower confidence bound $\hat{\beta}_h - z_{\alpha/2} \cdot \hat{\text{se}}$ |
| `res.ci_upper` | Upper confidence bound $\hat{\beta}_h + z_{\alpha/2} \cdot \hat{\text{se}}$ |
| `res.t_stat` | $\hat{\beta}_h / \hat{\text{se}}$ (NaN where no SE is available) |
| `res.horizons` | Array of horizons evaluated `[0, 1, ..., H]` |
| `res.labels` | `[]` for single-coefficient results; `['H', 'L']` / `['pos', 'neg']` for regime or sign results |
| `res.attrs["specification"]` / `res.metadata` | Reconstructible specification provenance dictionary (variables, instruments, controls, lag order, horizons, estimand, HAC kernel/bandwidth, per-horizon `N` and sample bounds, and weak-IV flags; survives DataFrame slicing) |
| `res.plot()` | Renders an impulse response plot with shaded confidence bands (one line and band per regime for regime results, one line per quantile for `lp_quantile`) |
| `res.summary()` | Self-describing tabular summary string reporting lag/control/SE/sample metadata, significance flags (`***` p<0.01, `**` p<0.05, `*` p<0.10, from the same $t$ or normal distribution as the bands), and an explicit weak-IV warning footer whenever `mop_f < mop_cv_10` or `first_stage_f < 10` |
| `res.to_markdown()` | Renders table formatted for Quarto, GitHub, or Obsidian |
| `res.to_latex()` | Generates a clean `\begin{tabular}` for LaTeX / Overleaf |
| `res.to_typst()` | Generates a `#table(...)` block for modern Typst documents |

For regime or sign results (`lp_state_dep`, `lp_state_dep_iv`, `lp_asymmetric`, `lp_garch_state`) the table carries one coefficient per label (`beta_H`/`beta_L`, `beta_pos`/`beta_neg`) and `res.point`, `res.se`, `res.ci_lower`, `res.ci_upper` and `res.t_stat` return a DataFrame indexed by `h` with one column per label.

### How Far to Trust the Bands at Long Horizons

`lp_hac`, `lp_state_dep` and `lp_iv` report Newey-West bands with $h+1$ lags and normal critical values. They are asymptotic, and with persistent series they are too narrow at long horizons. Share of 600 simulated samples of a bivariate VAR(2), with an observed shock, in which the nominal 90% band contains the true response:

| Function | Largest root | $T$ | $h=0$ | $h=1$ | $h=4$ | $h=8$ | $h=12$ | $h=20$ |
|---|---|---|---|---|---|---|---|---|
| `lp_hac` | 0.80 | 200 | 0.86 | 0.89 | 0.88 | 0.84 | 0.84 | 0.83 |
| `la_lp` | 0.80 | 200 | 0.87 | 0.88 | 0.89 | 0.87 | 0.88 | 0.88 |
| `lp_hac` | 0.98 | 200 | 0.85 | 0.86 | 0.85 | 0.79 | 0.74 | 0.66 |
| `la_lp` | 0.98 | 200 | 0.84 | 0.86 | 0.87 | 0.82 | 0.77 | 0.71 |
| `lp_hac` | 0.98 | 400 | 0.87 | 0.88 | 0.87 | 0.83 | 0.80 | 0.76 |
| `la_lp` | 0.98 | 400 | 0.87 | 0.86 | 0.89 | 0.86 | 0.83 | 0.81 |

`la_lp` adds lags of the variables as controls and needs no HAC correction (Montiel Olea and Plagborg-Møller 2021), and it is the better choice for the responses of persistent series beyond a few periods. It does not remove the small-sample bias of the estimate, so read a marginal result at a two- to five-year horizon with care whichever function you use. `lp_state_dep` behaved like `lp_hac` in the same samples.

---

## Instrumental Variable Local Projections (`lp_iv`)

When the policy intervention $x_t$ is endogenous (for example, policy interest rates reacting contemporaneously to economic shocks), standard OLS local projections suffer from omitted-variable bias. 

`lp_iv` implements Two-Stage Least Squares (2SLS) local projections using an external instrument $z_t$ (such as high-frequency monetary surprises or narrative tax changes):

$$\text{Stage 1: } x_t = \pi_{0,h} + \pi_{1,h} z_t + \text{controls} + v_{t,h}$$
$$\text{Stage 2: } y_{t+h} - y_{t-1} = \alpha_h + \beta_h \hat{x}_t + \text{controls} + \varepsilon_{t+h}$$

The block below first extends the synthetic dataset with the illustrative columns used in the rest of this page (an endogenous policy rate driven by a high-frequency surprise, two controls, government spending driven by a military-news instrument, and an unemployment rate in percent):

```python
from puremacro.lp import lp_iv

# Illustrative columns for the remaining examples (synthetic, seeded above)
df["hf_monetary_surprise"] = rng.standard_normal(T)
df["fedfunds"] = 0.7 * df["hf_monetary_surprise"] + 0.5 * rng.standard_normal(T)
df["inflation"] = rng.standard_normal(T)
df["commodity_prices"] = rng.standard_normal(T)
df["military_news"] = rng.standard_normal(T)
df["gov_spending"] = 0.6 * df["military_news"] + 0.5 * rng.standard_normal(T)
df["unemployment_rate"] = 6.0 + 1.5 * rng.standard_normal(T)   # percent

res_iv = lp_iv(
    df,
    y="gdp",
    x="fedfunds",
    z="hf_monetary_surprise",
    controls=["inflation", "commodity_prices"],
    horizon=16,
    lags=4,
    ci=0.90,
)

# First-stage F statistics across horizons
print("First stage F:", res_iv["first_stage_f"].values)
res_iv.plot(title="LP-IV: Monetary Transmission via External Instrument")
```

### Weak-instrument diagnostics (3.4.0)

`z` accepts a sequence as well as a single name, and every LP-IV row now
carries the **Montiel Olea & Pflueger (2013) effective F-statistic**
alongside its critical values:

| Column | Meaning |
|---|---|
| `first_stage_f` | With **one** instrument, the squared first-stage t-statistic (unchanged from 3.3.0). With **two or more**, it equals `mop_f`, because a robust joint Wald F is the only sensible scalar there |
| `mop_f` | The MOP effective F, $\hat{\pi}' (Z'Z) \hat{\pi} \; / \; \operatorname{tr}\!\big((Z'Z)^{-1} \hat{\Omega}_{zz}\big)$, with the same Newey-West bandwidth $L = h + 1$ as the horizon's HAC errors |
| `mop_cv_10`, `mop_cv_20` | Critical values at the 5% level for 10% and 20% worst-case Nagar bias |

The critical values are computed from the MOP closed form rather than
read off a table:

$$\text{cv}(K, \tau, \alpha) = \frac{\chi^2_{K, \, 1-\alpha}(K / \tau)}{K}$$

the $1 - \alpha$ quantile of a non-central $\chi^2$ with $K$ degrees of
freedom and non-centrality $K / \tau$, divided by $K$. For a single
instrument at $\alpha = 0.05$ this reproduces the published MOP values
**23.11** ($\tau = 10\%$) and **15.06** ($\tau = 20\%$) — and 37.42 at
5%, 12.04 at 30%:

```python
from puremacro.lp.iv import mop_critical_values   # not re-exported at puremacro.lp

mop_critical_values(1)                  # (23.10851121160664, 15.061552535779715)
mop_critical_values(1, tau=(0.05, 0.30))  # (37.417561545697716, 12.045036998377999)
mop_critical_values(2)                  # (19.294343449962533, 12.172075007359934)
```

For $K \ge 2$ the *full* MOP critical value is data dependent (it replaces
$K$ by an effective degrees of freedom estimated from the first-stage HAC
covariance). What `mop_cv_10` / `mop_cv_20` report is the $W = I$
reduction, which is exact for $K = 1$ and a reference point otherwise.

### Anderson-Rubin confidence sets

`anderson_rubin=True` (alias `weak_iv_robust=True`) adds `ar_lo`, `ar_hi`
and `ar_set_type`. The set $\{\beta_0 : AR(\beta_0) \le \chi^2_{K,\,1-\alpha}\}$
is inverted **in closed form** — the limit $AR(\pm\infty)$ decides whether
the tails are rejected, and the endpoints are Brent roots of
$AR - \text{cv}$ — rather than being read off a fixed grid, so an
interval far from the 2SLS point estimate is not silently truncated:

| `ar_set_type` | The set is | Read it as |
|---|---|---|
| `bounded` | $[\,$`ar_lo`, `ar_hi`$\,]$ | the usual interval; the instruments identify $\beta$ |
| `unbounded_rays` | $(-\infty,$ `ar_hi`$\,] \cup [\,$`ar_lo`$, \infty)$, with `ar_lo` > `ar_hi` | weak identification: a bounded interval does not exist |
| `all_real` | $(-\infty, \infty)$; `ar_lo` = $-\infty$, `ar_hi` = $+\infty$ | the instruments say nothing about $\beta$ |
| `empty` | $\varnothing$; both bounds NaN | every candidate is rejected — normally a misspecified or over-identified model |

```python
# Two instruments for one endogenous regressor
df["hf_surprise_2"] = 0.4 * df["hf_monetary_surprise"] + 0.6 * rng.standard_normal(T)
df["fedfunds2"] = (0.5 * df["hf_monetary_surprise"] + 0.5 * df["hf_surprise_2"]
                   + 0.5 * rng.standard_normal(T))

res_weak = lp_iv(
    df,
    y="gdp",
    x="fedfunds2",
    z=["hf_monetary_surprise", "hf_surprise_2"],
    controls=["inflation"],
    horizon=4,
    lags=4,
    ci=0.90,
    weak_iv_robust=True,
)

print(res_weak[["h", "beta", "mop_f", "mop_cv_10", "ar_lo", "ar_hi", "ar_set_type"]].round(4))
#    h    beta     mop_f  mop_cv_10   ar_lo   ar_hi ar_set_type
# h
# 0  0  0.0115  238.0877    19.2943 -0.0967  0.1123     bounded
# 1  1  0.1049  229.4756    19.2943 -0.0479  0.2764     bounded
# 2  2  0.1415  228.8576    19.2943 -0.0408  0.3303     bounded
# 3  3  0.0729  228.2393    19.2943 -0.1292  0.2407     bounded
# 4  4  0.0952  233.6795    19.2943 -0.1213  0.2832     bounded
```

Lag-augmented LP-IV is the same surface under a different variance
estimator. `la_lp` gained `z=`, `anderson_rubin=` and `weak_iv_robust=`,
and `la_lp_iv` is the instrument-first spelling of the same estimator
(`res.method == "la_lp_iv"`); both are exported from `puremacro.lp`:

```python
from puremacro.lp import la_lp_iv

res_la = la_lp_iv(
    df, y="gdp", x="fedfunds", z="hf_monetary_surprise",
    horizon=4, lags=4, ci=0.90, weak_iv_robust=True,
)
```

Lag augmentation (Montiel Olea & Plagborg-Møller 2021, *Econometrica*
89(4), 1789–1823) controls for one more lag of every series than the
non-augmented LP needs. The regression scores are then serially
uncorrelated, so the plain **Eicker-Huber-White (HC0)** standard error is
valid at every horizon, uniformly over the persistence of the data (their
§2.1 and Proposition 1). MOPM prove this for OLS local projections;
`la_lp_iv` carries it over to LP-IV and uses White — not HAC — everywhere:
in the second stage, in `mop_f`, and in the AR set (`lags = 0` is the
zero-lag Bartlett case). `first_stage_f` there equals `mop_f` for any
number of instruments.

**Lag count.** `la_lp` and `la_lp_iv` include `p_aug = n_lags + extra_lags`
lags of `x` and `y` and `control_lags` lags of each control (default
`p_aug`), with the same `p_aug` at every horizon. The default
`extra_lags=1` is MOPM's single extra lag: in a VAR(p) their LP controls
for p lags of all the series, one more than the p − 1 lags that the LP
representation needs (§4.1, p. 20), so `n_lags = p − 1` reproduces their
specification exactly. A larger `n_lags` is the conservative choice, and
MOPM note that it has no asymptotic efficiency cost (§6, p. 28). No source
recommends `p + h` lags. The lag specification is recorded on the result:

```python
from puremacro.lp import la_lp

res_ols = la_lp(df, y="gdp", x="fedfunds", horizon=8, lags=4, ci=0.90)
print(res_ols.attrs["extra_lags"], res_ols.attrs["p_aug"])
# 1 5
```

> **Changed after 4.3.0.** The default used to be
> `extra_lags = max(horizons)` lags at every horizon. The estimate at a
> given `h` therefore depended on the largest horizon requested,
> `horizons=[0]` got no augmentation, and controls got only `n_lags` lags.
> To reproduce old results exactly, pass
> `extra_lags=max(horizons), control_lags=n_lags`.

> **Clustering is not supported.** Neither `lp_iv` nor `la_lp_iv` takes a
> `cluster=` argument, and no weak-instrument statistic on this page is
> cluster-robust: the variance is Newey-West HAC in `lp_iv` and White in
> `la_lp_iv`. Cluster-robust panel inference lives in `panel_lp` /
> `panel_lp_dk` (§ Panel Local Projections), which do **not** compute
> `mop_f` or AR sets. `puremacro.inference.weak_iv.olea_pflueger_f`,
> `anderson_rubin_test`, and `msw_bands` accept `lags=` (Bartlett-HAC, matching
> `lp_iv` when `lags=h+1`), `olea_pflueger_f` also accepts `controls=` and
> `cluster=`, and `puremacro.inference.weak_iv.instrument_influence` diagnoses
> whether a few outlier observations dominate first-stage variation $\sum \tilde{z}_t^2$.


---

## State-Dependent Local Projections (`lp_state_dep`)

Macroeconomic transmission often differs across economic regimes (e.g. recessions vs. expansions, or high vs. low debt regimes). `lp_state_dep` partitions responses based on a state variable $s_t$:

$$y_{t+h} - y_{t-1} = \alpha_h + F(s_t) \beta_h^H x_t + (1 - F(s_t)) \beta_h^L x_t + \text{controls} + \varepsilon_{t+h}$$

where $F(s_t) \in [0, 1]$ is the high-regime weight.

### Smooth Logistic vs. Sharp Threshold

- **Sharp Threshold (`transition="threshold"`)**: $F(s_t) = \mathbb{I}\{s_t > c\}$. Observations are discretely partitioned into high and low regimes.
- **Smooth Transition (`transition="logistic"`, default)**: $F(s_t) = \frac{1}{1 + \exp(-\gamma (s_t - c) / \sigma_s)}$, where $\sigma_s$ is the sample standard deviation of the state, so $\gamma > 0$ is the speed of transition in standard deviations of $s_t$ (Auerbach & Gorodnichenko 2012 use $\gamma = 1.5$ on a standardized state).

The cutoff $c$ is the `threshold` argument **on the raw scale of the state variable**: `threshold=6.5` on an unemployment rate in percent means 6.5 %. The default `threshold=None` splits at the sample mean of the state (the standardized-zero convention of Auerbach-Gorodnichenko). A cutoff that leaves every observation in one regime raises a `ValueError` naming the state's range instead of a singular regression.

### Which coefficients switch with the regime (`interact`)

By default (`interact="all"`) the constant and every control — the `lags` lags of `x`, `y` and each control, plus the contemporaneous controls, stacked in $w_t$ — are interacted with $F(s_t)$, so each regime has its own intercept and control coefficients:

$$y_{t+h} - y_{t-1} = \beta_h^H F(s_t) x_t + \beta_h^L (1 - F(s_t)) x_t + F(s_t)(\alpha_h^H + \Gamma_h^H w_t) + (1 - F(s_t))(\alpha_h^L + \Gamma_h^L w_t) + \varepsilon_{t,h}.$$

This is the specification of Ramey & Zubairy (2018, eq. 2); with a threshold transition the point estimates equal one regression per regime. `interact="intercept"` keeps regime-specific intercepts with common control coefficients, and `interact="none"` pools both, which is how the function behaved before the option existed. Pooling is not innocuous: when outcome levels, shock means or control dynamics differ across regimes it biases $\beta^H$ and $\beta^L$ ([issue #217](https://github.com/jalonso1979/puremacro/issues/217)). Every row also carries `diff_HL`, `se_diff_HL` and `p_diff_HL` (a HAC test of $\beta^H = \beta^L$) and the effective regime sizes `n_eff_H`, `n_eff_L`.

The state enters as dated in `df` by default (`state_lag=0`). Ramey-Zubairy and Auerbach-Gorodnichenko date it at $t-1$ so the contemporary shock cannot move the regime weight; pass `state_lag=1` (or a pre-lagged column) to shift the state by one period before computing $F(s_{t-\text{state\_lag}})$. Lags are built by shifting rows, so to exclude a period set `x` (or the instrument) to `NaN` there rather than dropping the rows.

```python
from puremacro.lp import lp_state_dep

# Smooth transition around 6.5 % unemployment (state_var= is an alias of state=)
res_state = lp_state_dep(
    df,
    y="gdp",
    x="gov_spending",
    state="unemployment_rate",
    transition="logistic",
    gamma=3.0,
    threshold=6.5,
    horizon=12,
    lags=2,
    ci=0.90,
)

print(res_state[["h", "beta_H", "se_H", "beta_L", "se_L"]].head())
print(res_state.summary())              # one row per horizon and regime, with flags
print(res_state.point.head())           # DataFrame with columns H and L
res_state.plot(title="Spending multiplier: high vs low unemployment")
```

---

## State-Dependent LP-IV (`lp_state_dep_iv`)

Following Ramey & Zubairy (2018, *JPE*), evaluating state-dependent government spending multipliers requires instrumenting the interaction terms to identify state-specific causal effects:

$$\text{Endogenous: } [F(s_t) x_t, \; (1 - F(s_t)) x_t]$$
$$\text{Instruments: } [F(s_t) z_t, \; (1 - F(s_t)) z_t]$$

`lp_state_dep_iv` estimates both first-stage regressions, checks regime-specific instrument relevance via first-stage F statistics (`first_stage_f_H`, `first_stage_f_L`) and Sanderson–Windmeijer (2016) conditional first-stage F statistics (`cond_f_H`, `cond_f_L`), and computes second-stage responses with HAC inference. `threshold`, `gamma`, `interact`, and `state_lag` follow the `lp_state_dep` conventions above; with `interact="all"` and a threshold, `first_stage_f_H` and `first_stage_f_L` are the within-regime first-stage F statistics (equal to `cond_f_H` and `cond_f_L`), whereas under `transition="logistic"` they report the Sanderson–Windmeijer conditional F statistics on the smooth regime-weighted endogenous regressors. The coefficient is the response to $x_t$: for Ramey-Zubairy's integral multiplier $\sum_{j \le h} y_{t+j} / \sum_{j \le h} g_{t+j}$, pass `cumulative=True` (see the next section and `puremacro.examples.ramey_zubairy_2018_multipliers`).

```python
from puremacro.lp import lp_state_dep_iv

res_rz = lp_state_dep_iv(
    df,
    y="gdp",
    x="gov_spending",
    z="military_news",
    state="unemployment_rate",
    threshold=6.5,          # 6.5 % unemployment, raw scale of the state
    transition="threshold", # Or 'logistic'
    horizon=16,
    lags=4,
    ci=0.90,
)

# Inspect high-slack vs low-slack multipliers and first-stage F stats
print(res_rz[["h", "beta_H", "first_stage_f_H", "beta_L", "first_stage_f_L", "p_diff_HL"]])

# Export the multipliers table directly to LaTeX for your manuscript
latex_table = res_rz.to_latex()
```

---

## Cumulative multipliers (cumulative=True)

Ramey and Zubairy (2018) define the fiscal multiplier at horizon $h$ as an integral, $\sum_{j=0}^{h} y_{t+j} / \sum_{j=0}^{h} g_{t+j}$. With `cumulative=True`, `lp_iv` and `lp_state_dep_iv` estimate it in one call per horizon list. At horizon $h$ the outcome is the window sum $\sum_{j=0}^{h} (y_{t+j} - y_{t-1})$ and the endogenous regressor is the window sum $\sum_{j=0}^{h} x_{t+j}$. The instrument stays dated at $t$. The coefficient is the integral multiplier, and results carry `is_cumulative=True` with "(cumulative)" in the method label. At $h=0$ the output is bit-identical to `cumulative=False`.

The coefficient equals Ramey and Zubairy's $\sum y_{t+j}$ form only when $y_{t-1}$ is among the controls, through `n_lags >= 1` or an explicit lag column. With `n_lags=0` and no lag of $y$, the estimand differs.

To exclude a period (for example World War II, as Ramey and Zubairy do), set $y$, $x$ and the instrument to NaN in that period, keep the rows, and rebuild any pre-lagged control columns. Do not drop rows: window sums need a regular time index, so an irregular date or period index raises an error. Indexes that are neither dates nor periods (for example integers) are not checked.

```python
from puremacro.examples.ramey_zubairy_2018_multipliers import RZ_CONTROLS, load_rz_data
from puremacro.lp import lp_iv, lp_state_dep_iv

rz = load_rz_data()
lin = lp_iv(rz, y="y", x="g", z="newsy", horizons=[7, 15], n_lags=0,
            controls=RZ_CONTROLS, cumulative=True)
st = lp_state_dep_iv(rz, y="y", x="g", z="newsy", state="slack_l", horizons=[7, 15],
                     n_lags=0, controls=RZ_CONTROLS, transition="threshold",
                     threshold=0.5, cumulative=True)
print(lin[["beta", "lo", "hi", "mop_f"]].round(2))
print(st[["beta_H", "beta_L", "first_stage_f_H", "first_stage_f_L", "p_diff_HL"]].round(2))
```

---

## Panel Local Projections (`panel_lp`, `panel_lp_dk` & `panel_lp_iv`)

For cross-country or regional panel datasets, `puremacro` provides two-way fixed-effects panel local projections with cluster-robust (`panel_lp`), Driscoll-Kraay (1998) standard errors (`panel_lp_dk`, or `panel_lp(..., cov_type="driscoll-kraay")`), and horizon-matched two-way fixed-effects 2SLS (`panel_lp_iv` with structural 2SLS residuals and entity-clustered sandwich standard errors).

The panel can be a **long-form** frame whose entity and time identifiers are columns (`unit_col=` / `time_col=`), or a frame already indexed by an `(entity, time)` `MultiIndex` whose level names are given by `entity_level=` / `time_level=`:

```python
from puremacro.lp import panel_lp, panel_lp_dk

# Long-form panel: one row per (country, date)
countries = [f"C{i}" for i in range(8)]
dates = list(pd.period_range("2000Q1", periods=60, freq="Q"))
panel_df = pd.DataFrame({
    "country": np.repeat(countries, len(dates)),
    "date": dates * len(countries),
})
panel_df["credit_shock"] = rng.standard_normal(len(panel_df))
panel_df["real_gdp"] = 0.5 * panel_df["credit_shock"] + rng.standard_normal(len(panel_df))

res_panel = panel_lp_dk(
    panel_df,
    y="real_gdp",
    x="credit_shock",
    unit_col="country",
    time_col="date",
    horizon=12,
    lags=2,
)
res_panel.plot(title="Panel LP: Credit Shock Response (Driscoll-Kraay SEs)")

# Same estimates from a frame already indexed by (country, date)
res_indexed = panel_lp_dk(
    panel_df.set_index(["country", "date"]),
    y="real_gdp", x="credit_shock",
    entity_level="country", time_level="date",
    horizon=12, lags=2,
)
assert np.allclose(res_panel.point, res_indexed.point)

# Cluster-robust SEs by entity, or Driscoll-Kraay through cov_type
res_cluster = panel_lp(panel_df, y="real_gdp", x="credit_shock",
                       unit_col="country", time_col="date", horizon=12, lags=2)
res_dk = panel_lp(panel_df, y="real_gdp", x="credit_shock",
                  unit_col="country", time_col="date", horizon=12, lags=2,
                  cov_type="driscoll-kraay")
assert np.allclose(res_dk.se, res_panel.se)
```

### Row Order and Missing Periods

In puremacro, all panel LP estimators sort the panel index `(unit, time)` before applying time shifts. Even if your input DataFrame contains unsorted rows, puremacro ensures bit-identical numerical results and guards against positional lag leakage.

Lags and horizons are measured in periods, not in rows. If a country lacks 2003Q2, the observations that need that quarter are dropped, and the result is the same whether its row is absent or holds `NaN`. A period that no unit observes raises an error: add it with `NaN` values, or pass `allow_index_gaps=True` to count rows. (`cce_panel_lp` refuses gaps in dated indexes, unless `allow_index_gaps=True`. `lp_iv_lewbel`, `estimate_distributional_lp` and `spatial_lp` only warn.)

The check understands dates, periods, equally spaced numbers and calendar codes such as 201012, 20101231 or 20104, also when they are stored as text. Holidays are not gaps in a panel of trading days. Labels that contain no date, such as `wave 3`, are taken as consecutive.

### Few Units: Finite-Sample Correction

With a handful of countries, uncorrected clustered errors are too small. By default these estimators multiply the variance by a finite-sample factor and use $t$ critical values:

| Errors | Variance factor | $K$ counts | $t$ degrees of freedom |
|---|---|---|---|
| clustered by unit (`panel_lp`, `panel_lp_iv`, `cce_panel_lp`, `lp_did`) | $\frac{G}{G-1}\cdot\frac{N-1}{N-K}$ | slopes, constant, period effects | $G-1$ |
| Driscoll-Kraay, Conley (`panel_lp_dk`, `panel_lp`) | $\frac{N}{N-K}$ | slopes, unit and period effects | $T-1$ |
| mean group (`mean_group_panel_lp`, CCE-MG) | none | | units $-\,1$ |

$G$ is the number of units, $T$ the number of periods and $N$ the number of observations. The clustered row is the convention of Stata's `xtreg, fe vce(cluster)`, of `reghdfe` and of R's `fixest`; the Driscoll-Kraay factor is that of `linearmodels`. `small_sample_correction=False` returns the uncorrected errors and normal critical values of versions up to 7.1.1.

Three panel estimators are not corrected: `lp_iv_lewbel`, `estimate_distributional_lp` and `spatial_lp` keep normal critical values, so read their bands with care when there are few units or periods. `lp_panel_regime_interaction` applies the $N/(N-K)$ factor, but its critical values are also normal.

The correction helps, but it does not make the bands exact. In 600 simulated panels of 8 units and 60 quarters, with a true response of $0.8^h$, the nominal 90% bands covered:

| Bands | $h=0$ | $h=2$ | $h=4$ | $h=8$ |
|---|---|---|---|---|
| clustered, corrected | 0.91 | 0.86 | 0.82 | 0.78 |
| clustered, uncorrected | 0.82 | 0.76 | 0.70 | 0.66 |
| Driscoll-Kraay, corrected | 0.91 | 0.85 | 0.82 | 0.77 |
| Driscoll-Kraay, uncorrected | 0.88 | 0.81 | 0.77 | 0.71 |

What remains at longer horizons is mostly bias: unit effects in a short panel pull the estimated response of a persistent outcome towards zero. More units do not remove it, only more periods do. In `lp_did` the number of treated units matters too: with 5 treated units out of 10, nominal 90% bands covered 0.67 at $h=0$ and 0.72 at $h=3$ (0.57 and 0.61 without the correction). The bandwidth of the Driscoll-Kraay kernel is set with `time_lags=`, and `result.metadata` records the type of errors, the bandwidth and the number of units, periods and observations at every horizon.

### Common Correlated Effects: Pooled (CCEP) vs. Mean Group (CCE-MG)

When unobserved global factors $f_t$ affect both outcomes and shocks, use `cce_panel_lp` (Pesaran, 2006), which augments the local projection with cross-sectional averages $\bar{z}_t$:

- **`estimator="pooled"` (default, CCEP)**: Estimates entity-FE pooled OLS augmented with contemporaneous cross-sectional means $(\bar{y}_t, \bar{x}_t, \bar{w}_t)$ and entity-clustered SEs (`cov_type="cluster"`). Appropriate when factor-loading projections are homogeneous across units; `LPResult.metadata` records `estimator="cce_panel_lp"`, `cce_estimator="cce_pooled"`, and `factor_loadings="homogeneous"`.
- **`estimator="mean_group"` (Pesaran CCE-MG)** (or `from puremacro.lp.cce import cce_mg_panel_lp`): Estimates separate unit-by-unit time-series LP regressions augmented with horizon-specific cross-sectional averages $(\overline{\Delta_h y_t}, \bar{x}_t, \bar{x}_{t-1}, \dots, \bar{w}_t, \dots)$, absorbing **heterogeneous** unit factor loadings $\lambda_i' f_t$ that bias CCEP whenever $\lambda_{y,i}$ correlates with regressors. Returns the cross-unit Mean Group slope and Pesaran (2006, eq. 56) nonparametric cross-unit SE (`cov_type="pesaran_mg"`), adds column `n_entities_used`, and records `estimator="cce_mean_group"`, `cce_estimator="cce_mean_group"`, and `factor_loadings="heterogeneous"` in `LPResult.attrs["specification"]` / `LPResult.metadata`.
- **Unit sufficiency & index chronology**: Units with fewer than `min_obs` valid observations (default `max(10, k_regs + 2)`) or rank-deficient unit designs are explicitly warned and recorded in `attrs["specification"]["excluded_entities_by_horizon"]` rather than silently dropped. Because conditioning on $(\overline{\Delta_h y_t}, \bar{x}_t)$ leaves $N \le 2$ unit slopes algebraically identical, CCE-MG requires at least 3 valid entities per horizon (raising `ValueError` otherwise). Both estimators validate duplicate index entries, non-finite inputs, and regular dated-index chronology unless `allow_index_gaps=True`.

```python
from puremacro.lp import cce_panel_lp
from puremacro.lp.cce import cce_mg_panel_lp

# Panel with correlated heterogeneous factor loadings lambda_i * f_t
n_u, n_t = 12, 40
f_common = np.cumsum(rng.normal(0.0, 0.5, size=n_t))
lam_x = np.linspace(0.4, 2.2, n_u)
lam_y = 2.0 * lam_x
cce_frames = []
for i in range(n_u):
    ex_i = rng.normal(0.0, 0.6, size=n_t)
    x_i = lam_x[i] * f_common + ex_i
    y_i = 0.5 * ex_i + lam_y[i] * f_common + rng.normal(0.0, 0.3, size=n_t)
    cce_frames.append(pd.DataFrame({
        "code": f"U{i:02d}",
        "date": pd.date_range("2010-01-01", periods=n_t, freq="QS"),
        "y": y_i,
        "x": x_i,
    }))
cce_panel = pd.concat(cce_frames, ignore_index=True).set_index(["code", "date"])

# Pooled CCE (homogeneous loadings) vs Pesaran (2006) CCE-MG (heterogeneous loadings)
res_ccep = cce_panel_lp(cce_panel, y="y", x="x", horizons=range(0, 5), n_lags=1)
res_ccemg = cce_panel_lp(
    cce_panel, y="y", x="x", horizons=range(0, 5), n_lags=1, estimator="mean_group"
)
res_ccemg_alias = cce_mg_panel_lp(cce_panel, y="y", x="x", horizons=range(0, 5), n_lags=1)
assert res_ccep.metadata["cce_estimator"] == "cce_pooled"
assert res_ccemg.metadata["factor_loadings"] == "heterogeneous"
assert np.allclose(res_ccemg["beta"], res_ccemg_alias["beta"])
```

---

## Standardized Signatures & Parameter Aliases

Every estimator exported by `puremacro.lp` (including `lp_state_dep` and `lp_did`) accepts the modern keyword-only arguments below in addition to the legacy names:

| Modern Parameter | Accepted Legacy Alias | Default | Description |
|---|---|---|---|
| `lags` | `n_lags` | `2` — except `la_lp` and `smooth_lp` (`4`) and `lp_did` (`0`) | Number of lag controls included in the projection (for `lp_did`: lagged outcome changes $\Delta y_{i,t-k}$ added as controls) |
| `horizon` | `horizons` | `20`, i.e. $h = 0 \dots 20$ — except `lp_iv_lewbel` and `lp_did` (`12`) | Max projection horizon (computes $h = 0 \dots H$) |
| `ci` | `alpha` | `0.90` — except `smooth_lp` (`0.95`) | Confidence interval coverage (e.g. `ci=0.95` $\leftrightarrow$ `alpha=0.05`) |

`ci` and `alpha` must be probabilities in $(0, 1)$: passing a percentage by mistake (`ci=90`) or `alpha=1.5` raises a `ValueError` instead of silently producing NaN bands. Passing both a canonical argument and its alias with disagreeing values (for example `n_lags=4, lags=1` or `alpha=0.05, ci=0.90`) raises a `ValueError` rather than silently overwriting one with the other. `lp_state_dep` additionally accepts `state_var=` as an alias of `state=`.

### Chronological Index & Provenance Contracts

When `df` (or a `Series` input) carries a `DatetimeIndex` or `PeriodIndex`, `lp_hac`, `lp_iv`, `estimate_distributional_lp`, and `estimate_quantile_lp` enforce chronological regularity before shifting rows:

- **Duplicate or unsorted/reversed dates** raise `ValueError` immediately (suggesting `df = df.sort_index()`).
- **Skipped periods (gaps)** raise `ValueError` by default so `.shift(-h)` and `.shift(lag)` never bridge missing quarters or months silently. Exclude episodes by setting the series to `NaN` while keeping the rows, or pass `allow_index_gaps=True` in non-cumulative `lp_hac` / `lp_iv` only when lag/horizon columns were pre-constructed (`cumulative=True` always requires gap-free spacing).
- **`±np.inf` values** raise `ValueError` naming the offending column and index label; `NaN` continues to mark missing observations dropped per horizon.

```python
# Inspect reconstructible specification provenance on any flagship LP result
spec = res.attrs["specification"]
assert spec["estimator"] == "lp_hac"
assert spec["n_lags"] == 4 and spec["bandwidth_rule"] == "h + 1"
```

---

## Comparison: Local Projections vs. SVAR

| Feature | Local Projections (`puremacro.lp`) | Structural VAR (`puremacro.var`) |
|---|---|---|
| **Underlying Philosophy** | Direct multi-step regression | Iterated 1-step linear model |
| **Persistence Assumption** | Robust to non-stationary persistence | Sensitive to unit roots in companion matrix |
| **State Dependence** | Built-in via interaction terms ($F(s_t) x_t$) | Requires non-linear TVP/Threshold VAR |
| **Efficiency at Long Horizons** | Higher variance at large $H$ | More efficient if VAR is correctly specified |
| **Data Requirements** | Long time series needed for high $H$ | Moderate samples suffice |
