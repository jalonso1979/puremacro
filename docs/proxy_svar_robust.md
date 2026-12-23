> 🇬🇧 English · 🇪🇸 [Español](es/proxy_svar_robust.md)

# Weak-IV-Robust Proxy-SVAR Inference (`proxy_svar_ar_set`)

`puremacro.var.identify.proxy_robust.proxy_svar_ar_set` computes weak-instrument-robust Anderson–Rubin (AR) confidence sets for structural impulse response functions (IRFs) in proxy-SVARs using the delta-method quadratic inversion of **Montiel Olea, Stock & Watson (2021, *Journal of Econometrics*)**.

Standard bootstrap or plug-in delta-method confidence intervals for external-instrument SVARs break down when the instrument is weakly correlated with the target structural shock: plug-in point estimates are biased toward OLS covariance ratios, and normal/bootstrap bands can undercover severely. The Montiel Olea–Stock–Watson AR confidence set remains valid uniformly across strong, weak, and completely irrelevant instruments.

---

## 1. Econometric Setup

Consider an $n$-variable reduced-form $\text{VAR}(p)$ with intercept:

$$Y_t = c + \sum_{\ell=1}^{p} A_\ell Y_{t-\ell} + u_t, \qquad \Gamma := \mathbb{E}[u_t z_t],$$

where $z_t$ is a scalar external instrument correlated with the target structural shock and uncorrelated with all other shocks. Under the **unit-effect normalization** with respect to variable $i_0 = \text{normalize\_var}$, the structural impulse response of variable $k = \text{target\_var}$ at horizon $h \ge 0$ to a shock raising variable $i_0$ by one unit on impact is:

$$\lambda_{k,h} = \frac{e_k' C_h(A) \Gamma}{e_{i_0}' \Gamma},$$

where $C_h(A)$ is the $h$-step reduced-form Wold moving-average matrix ($C_0(A) = I_n$).

### Anderson–Rubin Quadratic Inversion

Testing $H_0: \lambda_{k,h} = \lambda$ is equivalent to testing the moment restriction:

$$m_{k,h}(A, \Gamma; \lambda) = e_k' C_h(A) \Gamma - \lambda (e_{i_0}' \Gamma) = 0.$$

Using the joint Newey–West (or Eicker–Huber–White) HAC covariance matrix $\hat{V}_\theta$ of $(\text{vec}(\hat{A})', \hat{\Gamma}')'$, the AR Wald statistic at candidate $\lambda$ is:

$$\text{AR}_{k,h}(\lambda) = \frac{\big(\hat{d}_{1,h} - \lambda \hat{d}_0\big)^2}{\hat{v}_{11,h} - 2 \lambda \hat{v}_{10,h} + \lambda^2 \hat{v}_{00}},$$

where $\hat{d}_{1,h} = e_k' C_h(\hat{A}) \hat{\Gamma}$, $\hat{d}_0 = e_{i_0}' \hat{\Gamma}$, and $\hat{v}_{ij,h}$ are delta-method variance terms formed from the analytical gradient of $e_k' C_h(A) \Gamma$. Inverting $\text{AR}_{k,h}(\lambda) \le \chi^2_{1, \text{level}}$ yields the scalar quadratic inequality:

$$a_h \lambda^2 + b_h \lambda + c_h \le 0,$$

whose solution at each horizon $h$ falls into exactly one of four classes:

| `set_type` | Condition | Geometric Form |
|---|---|---|
| `"bounded"` | $a_h > 0,\ \Delta_h \ge 0$ | Closed finite interval $[r_{\text{left}}, r_{\text{right}}]$ |
| `"union_of_rays"` | $a_h < 0,\ \Delta_h > 0$ (or $a_h = 0, b_h \neq 0$) | Unbounded union $(-\infty, r_{\text{left}}] \cup [r_{\text{right}}, +\infty)$ |
| `"real_line"` | $a_h \le 0,\ \Delta_h \le 0$ ($b_h = 0, c_h \le 0$ if $a_h = 0$) | Entire real line $(-\infty, +\infty)$ |
| `"empty"` | $a_h > 0,\ \Delta_h < 0$ (or $a_h = b_h = 0, c_h > 0$) | Empty set $\emptyset$ |

At $h = 0$ with $k \neq i_0$, this quadratic coincides exactly with the just-identified IV Anderson–Rubin confidence set (`puremacro.lp.iv` / `puremacro.inference.weak_iv`) on the reduced-form residual regression.

---

## 2. Executable Quickstart (Offline)

The example below compares delta-method normal bands against weak-IV-robust AR confidence sets under both a strong instrument and a weak instrument:

```python
import numpy as np
import pandas as pd
from puremacro.var.identify.proxy_robust import proxy_svar_ar_set

rng = np.random.default_rng(42)
T, p = 250, 1
A_true = np.array([[0.75, 0.10], [-0.10, 0.75]])
B_true = np.array([[1.0, 2.0], [0.8, -2.0]])

eps = rng.standard_normal((T + 50, 2))
u = eps @ B_true.T
Y = np.zeros((T + 50, 2))
for t in range(1, T + 50):
    Y[t] = A_true @ Y[t - 1] + u[t]
df = pd.DataFrame(Y[50:], columns=["policy_rate", "output"])

# Strong external instrument
z_strong = 1.5 * eps[50:, 0] + rng.standard_normal(T)
res_strong = proxy_svar_ar_set(
    df, z_strong, p=p, horizon=8, target_var=1, normalize_var=0, level=0.95
)
print(res_strong.summary())

# Weak external instrument (AR correctly signals weak identification)
z_weak = 0.10 * eps[50:, 0] + rng.standard_normal(T)
res_weak = proxy_svar_ar_set(
    df, z_weak, p=p, horizon=8, target_var=1, normalize_var=0, level=0.95
)
print("Strong first-stage F:", round(res_strong.first_stage_F, 2), "status:", res_strong.status)
print("Weak   first-stage F:", round(res_weak.first_stage_F, 2), "status:", res_weak.status)
print(res_weak.to_frame(digits=3)[["h", "point", "dm_lower", "dm_upper", "set_type"]].head())
```

---

## 3. API & `ProxyARSetResult` Reference

```text
proxy_svar_ar_set(
    Y,
    z,
    p,
    *,
    horizon=20,
    target_var=0,
    normalize_var=0,
    level=0.95,
    hac="newey_west",
    bandwidth=None,
) -> ProxyARSetResult
```

### Key Arguments

| Parameter | Description |
|---|---|
| `Y` | `(T, n)` array or `DataFrame` of endogenous VAR series (finite values only). |
| `z` | External instrument (may contain `NaN` outside the proxy window). A dated Series is matched by date to a dated DataFrame `Y`; otherwise the length must be `T` or `T - p`. |
| `p` | VAR lag order (`p >= 1`). |
| `horizon` | Maximum IRF horizon `H >= 0` (returns `H + 1` horizons `0..H`). |
| `target_var` | Index `k` of the response variable (`0 <= k < n`). |
| `normalize_var` | Index `i0` of the unit-effect denominator variable (`0 <= i0 < n`). |
| `level` | Nominal confidence level strictly in `(0, 1)` (default `0.95`). |
| `hac` | `"newey_west"` (Bartlett HAC; default) or `"ehw"` (lag-0 Eicker–Huber–White). |
| `bandwidth` | Non-negative integer Bartlett lag truncation; `None` selects `min(T_z - 1, floor(4 * (T_eff / 100)^(2/9)))` for Newey–West and `0` for EHW. |

### `ProxyARSetResult` Attributes & Methods

| Member | Description |
|---|---|
| `point`, `se`, `dm_lower`, `dm_upper` | Plug-in unit-effect IRF estimates, delta-method HAC SEs, and normal CIs. |
| `ar_lower`, `ar_upper` | Outer AR bounds (`-inf`/`+inf` when unbounded, `nan` when empty). |
| `endpoints`, `intervals` | Exact ordered quadratic roots `(r_left, r_right)` and disjoint closed intervals per horizon. |
| `set_type`, `status` | Per-horizon set class (`"bounded"`, `"union_of_rays"`, `"real_line"`, `"empty"`) and overall `status`. |
| `a`, `b`, `c` | Quadratic coefficients of $a_h \lambda^2 + b_h \lambda + c_h \le 0$. |
| `first_stage_F` | Olea–Pflueger (2013) HAC effective $F$-statistic on `normalize_var`. |
| `Gamma`, `A_list`, `vcov` | Estimated $\hat{\Gamma}$, VAR matrices, and joint HAC covariance of $(\text{vec}(\hat{A}), \hat{\Gamma})$. |
| `.contains(h, val)`, `.ar_stat(h, val)` | Exact set membership check and AR Wald statistic evaluation. |
| `.summary()`, `.to_frame()`, `.plot()` | Formatted text report, tidy `DataFrame`, and lazy-imported grayscale figure. |
| `.to_markdown()`, `.to_latex()`, `.to_typst()` | Publication table exports. |

---

## References

- Anderson, T.W. and Rubin, H. (1949). Estimation of the parameters of a single equation in a complete system of stochastic equations. *Annals of Mathematical Statistics*, 20(1), 46–63.
- Montiel Olea, J.L., Stock, J.H. and Watson, M.W. (2021). Inference in structural vector autoregressions identified with an external instrument. *Journal of Econometrics*, 225(1), 74–97.
- Newey, W.K. and West, K.D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.
- Olea, J.L.M. and Pflueger, C. (2013). A robust test for weak instruments. *Journal of Business & Economic Statistics*, 31(3), 358–369.
