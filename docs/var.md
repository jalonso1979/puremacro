> 🇬🇧 English · 🇪🇸 [Español](es/var.md)

# VAR & FAVAR

`puremacro.var` fits a reduced-form VAR and then answers the only question a
reduced form cannot: *which* of the correlated innovations was the shock. Every
identification scheme in `puremacro.var.identify` takes the same reduced form
and differs only in what it is willing to assume — a recursive ordering, a
long-run neutrality, a sign pattern, an external instrument, a variance break.
Picking between them is the modelling decision; the code deliberately makes them
interchangeable so the choice can be made on economics rather than on which one
was easiest to wire up.

Nothing on this page touches the network. Everything takes an ndarray; `favar`
also accepts a DataFrame and keeps its column names.

```python
from puremacro.var import lag_select
from puremacro.var.identify import cholesky

Y = ...                                   # (T, n) ndarray, rows time-ordered
p = lag_select(Y, maxlags=8, ic="bic")
res = cholesky(Y, p=p, horizon=20, n_boot=500, ci=0.9, seed=0)
print(res.summary())
res.irf_point[4, 1, 0]                    # variable 1 at h=4 to shock 0
```

## The reduced form

`fit_var(Y, p)` is OLS with a constant. It returns a frozen
`VarEstimateResult`:

| attribute | shape | what it is |
|---|---|---|
| `A_list` | list of `p` arrays, each `(n, n)` | `A_1 … A_p`, lag 1 first |
| `c` | `(n,)` | intercept |
| `Sigma` | `(n, n)` | residual covariance, denominator `T − p − 1 − np` |
| `resid` | `(T − p, n)` | reduced-form residuals |
| `X` | `(T − p, 1 + np)` | design matrix, constant in column 0 |

`Sigma` carries the full degrees-of-freedom correction, not `T − p`. The
dataclass is iterable and indexable, so the five-tuple unpack every internal
caller uses still works:

```python
from puremacro.var import fit_var

A_list, c, Sigma, resid, X = fit_var(Y, p=2)     # equivalent
```

`lag_select(Y, maxlags=8, ic="bic")` returns an int; `ic` accepts `"aic"`,
`"hq"` or `"bic"` and raises on anything else.
It minimises `log|Σ̂_p|` plus the usual penalty in the coefficient count `n²p`
(intercepts excluded). `Σ̂_p = U′U/N` is the maximum-likelihood covariance, not
the degrees-of-freedom-corrected `Sigma` above, and every order is evaluated on
the same `N = T − maxlags` observations. The result therefore equals the choice
of `VAR.select_order` in statsmodels over orders `1 … maxlags` (statsmodels also
considers order 0). Missing values raise; orders the sample cannot estimate are
dropped with a warning. In a short sample, choose `maxlags` with care: when the
longest order leaves few residual degrees of freedom, all three criteria pick it
whatever the true order is. `lag_select` warns when its choice leaves fewer than
`3n` and names a `maxlags` that does not.
`companion(A_list)` returns the `(np, np)` companion matrix and
`is_stable(A_list)` tests `max |eig| < 1.0` on it.

`irf`, `fevd` and `historical_decomp` in `puremacro.var.irf` work off
`(A_list, B0)` directly — `historical_decomp` wants the residuals as well — for
when you have an impact matrix from somewhere else. `gfevd` takes
`(A_list, Sigma)` instead and needs no impact matrix at all: it is the
Pesaran–Shin generalised decomposition — order-invariant, rows that do not
naturally sum to one, rescaled to sum to one under the default `normalize=True`
(the Diebold–Yılmaz convention).

## `(H+1, n, n)` — say it out loud once

**Every IRF, FEVD and band array in this package is `(horizon, response,
shock)`.** `irf_point[h, i, j]` is the response of variable `i` at horizon `h`
to a one-standard-deviation shock in structural equation `j`. Horizon `0` is
impact, so an array with `horizon=20` has 21 rows.

This is worth stating because the two axes that are not the horizon are both
length `n` and a transposition is silent: it produces plausible-looking impulse
responses with the roles of response and shock swapped. `ProxySVARResult`
shipped as `(n, n, H+1)` until 0.47.0 flipped it to match the other result
dataclasses. The low-level wild-bootstrap helper still uses the other convention —
`inference.wild_bootstrap.wild_bootstrap_var` returns `(n, n, H+1)` and the
legacy `bootstrap="wild"` branch of `proxy_svar` transposes it back on the way
out — so if you write your own `impact_fn` and call that layer directly, you
must transpose yourself.

The exceptions are the results that have no `n` shocks to report.
`GKRobustBandsResult`'s arrays are `(H+1, n)` — it describes a single named
shock, so the shock axis is gone rather than degenerate — `FAVARResult`'s panel
frames are `(H+1, N)` for the same reason, and the regime GIRFs in
`puremacro.var.regime` carry a regime axis instead (last section).

## The identification schemes

Everything in the table is importable from `puremacro.var.identify`. The
"needs" column names the argument that carries the assumption — what you decide
beyond `Y`, `p` and `horizon`. Several of them have a default
(`permanent_var_idx=0`, `target_idx=0`, `max_fev_at=1`, `shock_idx=0`);
defaulting is still choosing.

| call | assumption | needs |
|---|---|---|
| `cholesky` | recursive contemporaneous ordering | `ordering` (optional) |
| `bq` | one shock has all the long-run effect on one variable | `permanent_var_idx`, `cumulate` |
| `sign_restrictions` | IRF signs at named horizons | `restrictions` |
| `sign_zero` | signs **and** exact zeros on the impact matrix | `zero_constraints`, `sign_constraints` |
| `narrative_sign_svar` | signs plus the sign or dominance of a shock on named dates | `sign_matrix`, `restrictions` |
| `proxy` | an observable correlated with one shock, orthogonal to the rest | `instrument_series` |
| `identify_maxshare` | the shock is the one that explains most of a variable's FEV | `target_idx`, `max_fev_at` |
| `hetero` | shock variances shift across two known regimes | `regime_indicator` |
| `magmav_svar` | shock variances shift at dates the estimator finds itself | — |
| `non_gaussian_svar` | at most one shock is Gaussian | — |
| `gk_robust_bands` | signs, but reported as an identified *set* | `restrictions`, `shock_idx` |

Two naming traps. `puremacro.var.identify.cholesky` is the **function**
`cholesky_svar`, not the submodule — the package `__init__` shadows it, as it
does for `bq`, `proxy`, `hetero`, `maxshare` and `sign_zero`. And **the
identified shock is column 0** of `B` in `proxy` (whatever `shock_target_idx`
you passed), in `identify_maxshare` and in `sign_restrictions`, and column 0 is
the most non-Gaussian shock in `non_gaussian_svar`. The two schemes that let you
name the shock instead are `narrative_sign_svar` (per restriction, and per
column of `sign_matrix`) and `gk_robust_bands` (`shock_idx`).

### Cholesky

```python
from puremacro.var.identify import cholesky, compute_chol_shocks

res = cholesky(Y, p=4, horizon=20, ordering=[2, 0, 1], n_boot=500, ci=0.9, seed=0)
t_index, eps = compute_chol_shocks(Y, p=4, ordering=[2, 0, 1])   # (T-p,), (T-p, n)
```

`ordering` permutes the variables before the factorisation and then **un-permutes
both axes on the way out**, so `irf_point[h, i, j]` always means "variable `i`
responding to the shock attached to variable `j`" in your original column order,
no matter what ordering you passed. Reorder the variables and the numbers change;
the axis labels do not. `compute_chol_shocks` follows the same rule and returns
the shocks themselves — `ε_t = L⁻¹ u_t` — with `t_index` giving the row offsets
into `Y` so you can map them back to dates for an LP-IV or a narrative check.

### Blanchard–Quah

`bq(Y, p=..., horizon=..., permanent_var_idx=0, cumulate=True)` imposes that
only the shock in column `permanent_var_idx` has a non-zero long-run effect on
the *level* of that variable: `(I − ΣA_i)⁻¹ B` is lower triangular once that
variable is moved first. Shock `permanent_var_idx` is the permanent one (supply,
technology); the others have no long-run effect on it.

**Which responses come back cumulated depends on how each column entered, and
`cumulate=` says so.** The VAR must be stationary, so a variable with a unit
root enters in first differences and a stationary one may enter in levels.
Cumulating the response of a differenced variable over the horizon gives the
response of its level. Cumulating a variable that is already in levels gives
the running sum of its response, which converges to `((I − ΣA_i)⁻¹ B)[i, :]`
instead of returning to zero — a permanent effect the identification rules
out.

| specification | columns of `Y` | `cumulate` | `irf_point[h, i, j]` |
|---|---|---|---|
| Blanchard–Quah (1989) | `[100·Δlog GNP, unemployment rate]` | `[0]` | row 0: % deviation of the level of GNP; row 1: deviation of the unemployment rate, in points |
| Galí (1999), hours in differences | `[100·Δlog productivity, 100·Δlog hours]` | `True` (default) | both rows: % deviation of the level |
| hours in levels (the CEV critique) | `[100·Δlog productivity, log hours]` | `[0]` | row 1: deviation of log hours, not cumulated |
| raw responses of the columns as entered | any | `False` | no row cumulated |

Blanchard and Quah define `X = (ΔY, U)′` with `Y` the log of GNP and `U` the
*level* of the unemployment rate, and obtain the effect on the level of `Y`
after `k` periods as the partial sum of the `ΔY` responses (NBER WP 2737, 1988,
p. 3); their figures plot the log of output and the unemployment rate itself.
So for their system:

```python
import numpy as np
from puremacro.var.identify import bq

# gnp, urate: your quarterly series of real GNP and the unemployment rate (%)
Y = np.column_stack([100 * np.diff(np.log(gnp)), urate[1:]])   # (Δ log GNP, U)
res = bq(Y, p=4, horizon=40, permanent_var_idx=0, cumulate=[0])
res.irf_point[:, 0, 1]   # log GNP (%) after the demand shock: returns to 0
res.irf_point[:, 1, 1]   # unemployment rate (points) after the demand shock: returns to 0
res.irf_point[:, 0, 0]   # log GNP after the supply shock: the permanent effect
```

`cumulate=True` is the default and the behaviour of every earlier release (all
rows cumulated), which is right when every column is differenced; it is wrong
for BQ's own `(Δy, u)` system, where it turns the unemployment response into a
spurious permanent effect. A list of indices, or a boolean mask of length `n`,
cumulates only those rows. The same transformation is applied to every
bootstrap draw before the percentiles are taken, so `irf_lower` and
`irf_upper` are bands of the object you asked for. Do not `cumsum` a cumulated
row again, and do not `np.diff` cumulated bands to recover a levels variable —
the difference of two quantiles is not a quantile; pass `cumulate=` instead.
If `(I − ΣA_i)` is singular the call raises a `LinAlgError` naming the
near-unit-root, rather than returning an inverse of a singular matrix.

### Sign restrictions, and the four different formats

The sign-restriction family does not share one argument format, because the
schemes restrict different objects. This is the table to check before typing:

| call | argument | format | restricts |
|---|---|---|---|
| `sign_restrictions` | `restrictions` | `{h: [s₀ … s_{n−1}]}` | responses to **shock column 0** at horizon `h` |
| `gk_robust_bands` | `restrictions` | `{h: [s₀ … s_{n−1}]}` | responses to shock `shock_idx` |
| `narrative_sign_svar` | `sign_matrix` | `{h: S}`, `S` shape `(n, n)` or `(n,)`; a bare array means `{0: S}` | `S[i, j]` restricts variable `i` to shock `j`; an `(n,)` vector restricts shock 0 |
| `sign_zero` | `sign_constraints`, `zero_constraints` | `{(i, j): ±1}`, `[(i, j)]` | entries of `B0` — impact only, horizon 0 |

`0` means unrestricted in the sign-matrix APIs. In `sign_zero`'s dictionary,
omit an entry for no restriction; its values must be `+1` or `-1`.
`sign_restrictions` makes `n_draws=2000`
draws by default and raises `RuntimeError` if none is
admissible; `n_accepted / n_draws` is in the `summary()` and is the number to
look at before believing the bands, since a 1% acceptance rate means the median
is a median over twenty draws.

**What the band contains.** Each draw of `sign_restrictions` takes a VAR from
the Normal–inverse-Wishart posterior and one Haar-uniform rotation of it, so
the band holds estimation uncertainty and the width of the identified set
(Uhlig 2005; Rubio-Ramírez, Waggoner & Zha 2010). It narrows as the sample
grows, but only down to the identified set. `bayes_draws=False` holds the VAR
at its OLS estimate and only rotates it. The result is a set of quantiles
*within the estimated identified set*, not a confidence or credible band: it is
about as wide with 80 observations as with 800 and, beyond the first few horizons,
can be several times narrower than the posterior band.

```python
from puremacro.var.identify import sign_restrictions

res = sign_restrictions(Y, p=4, horizon=20, restrictions={0: [1, 1, 0]})   # posterior band
rot = sign_restrictions(Y, p=4, horizon=20, restrictions={0: [1, 1, 0]},
                        bayes_draws=False)                                 # rotations of the OLS fit
```

`svar_sign_narrative` in `puremacro.var.svar` has the same switch. Its `alpha`
is the probability in *each* tail, so the default `alpha=0.16` returns the 16th
and 84th percentiles, a 68% band. Its `gk_lower` and `gk_upper` are the smallest
and largest responses over rotations of the OLS estimate: an estimate of the
identified set, without estimation uncertainty. For bounds that are robust to
the prior on rotations *and* carry estimation uncertainty use
`gk_robust_bands` or `gk_robust_bands_from_gibbs`.

`sign_zero` is the odd one out in the whole subpackage: it takes `A_list` and
`Sigma` rather than `Y`, it returns only `B0` and `Q` (no IRFs), and a failed
search does not raise — inspect `success`, which is `False` with `B0=None` when
no draw satisfied everything within `n_draws=1000`.

**`B0` is one point of the identified set, not an estimate.** The search returns
the first admissible rotation, and with `rng=None` it always starts from the same
seed, so repeated calls agree although nothing pins the matrix down. Another seed
gives another `B0` with the same likelihood: with one zero and two signs in a
three-variable system the impact of the restricted shock can range from about
zero to almost a full standard deviation. To report results, use `sign_zero_arrw`
([ARRW sampler](var_arrw.md)), which draws the reduced form and the rotation and
returns responses with bands.

`sign_zero` orients each column against all its signs together, then checks
every sign and zero, orthogonality, and covariance before returning success.
Zero tolerances are relative to each variable's residual standard deviation.
The sequential zero-projection search can miss feasible rotations, so a failed
finite search is not an infeasibility certificate. Invalid coordinates, signs,
draw counts or covariance inputs raise an error. Recheck matrices accepted by
older versions if multiple signs constrained the same column.

### Narrative sign restrictions

Antolín-Díaz & Rubio-Ramírez (2018), with Ludvigson–Ma–Ng magnitude bounds
attached. Three kinds of `NarrativeRestriction`:

| `kind` | says | extra fields |
|---|---|---|
| `"shock_sign"` | shock `j` had this sign on this date (AD-RR Type I) | `sign` |
| `"hd_dominance"` | shock `j` was the most (`"most"`, Type II) or overwhelmingly the most (`"overwhelming"`, Type III) important driver of variable `i` over a window | `variable`, `window`, `dominance` |
| `"shock_bound"` | the absolute magnitude of shock `j` on this date lies in a stated range (LMN 2021) | `min_magnitude`, `max_magnitude` |

```python
from puremacro.var.identify import narrative_sign_svar, NarrativeRestriction

res = narrative_sign_svar(
    Y, p=4, horizon=20,
    sign_matrix={0: [+1, +1, 0]},
    restrictions=[NarrativeRestriction(kind="shock_sign", date=100, shock=0, sign=+1)],
    n_draws=2000, ci=0.9, seed=0,
)
res.ess, res.n_narrative_accepted, res.restriction_fail_counts
```

`date` is a row index into `Y` when `dates=None`, and a timestamp located in
`dates` otherwise. A bare `(date, shock, sign)` tuple is accepted as Type I
shorthand, and a `puremacro.narrative.NarrativeEvent` is adapted to one using its
announcement date and sign, targeting shock 0.

Two diagnostics carry the weight of the method. `restriction_fail_counts` gives,
per restriction, how many of the traditionally-accepted draws it killed — a
count of zero means the restriction did nothing and a count equal to
`n_traditional_accepted` means it killed everything. And `ess` is the Kish
effective sample size of the AD-RR importance weights: when `ess` is far below
`n_narrative_accepted`, a handful of draws are carrying the bands and the
percentiles are not describing what they appear to describe. Every draw takes
its own reduced form from the conjugate Normal-Inverse-Wishart posterior,
truncated to stable VARs; `bayes_draws=False` fixes it at OLS instead, with the
meaning described above.

### Proxy / external instrument

```python
from puremacro.var.identify import proxy

res = proxy(Y, p=4, horizon=20, instrument_series=z, n_boot=500, ci=0.9, seed=0)
res.first_stage_F        # Olea-Pflueger effective F
res.B[:, 0]              # the identified impact vector
```

**Give both series a calendar.** When `Y` is a DataFrame and the instrument a
Series, both with a `DatetimeIndex` or `PeriodIndex`, they are matched by date:
the instrument may start earlier or end later than the data, month-start and
month-end labels agree, and periods without a value count as missing. Weekly and
fiscal `PeriodIndex` labels match the time stamps inside each period, daily data
are matched by day, and data with several rows per day by time stamp. Quarterly
and annual time stamps are read as calendar quarters and years, so use a
`PeriodIndex` such as `Q-JAN` for fiscal ones. Without two
calendars they are matched by position, which is only accepted when the
instrument has `T` values (one per row) or `T − p` (one per residual); any other
length raises. An instrument that runs past the end of the data would otherwise
be paired with the wrong months, and only a collapsed `first_stage_F` would show
it. `n_proxy_obs` counts the dates used. `Instrument.to_proxy_svar`,
`svar_proxy` and `proxy_svar_ar_set` follow the same rule.

The matched instrument is demeaned. Under the Mertens–Ravn / Stock–Watson assumptions
`Π = Cov(u, z)/Var(z)` **is** the impact column up to scale, and the
normalisation that pins the scale is `b₁′ Σ⁻¹ b₁ = 1`, which follows from
`Σ = BB′`. So the impact vector is

```
b₁ = Π / sqrt(Π′ Σ⁻¹ Π)
```

computed through a Cholesky solve rather than an explicit inverse. This is worth
spelling out because the obvious-looking alternative, `(Σ Π)/sqrt(Π′ Σ Π)`, is
what this package shipped from 0.92.0 to 1.8.0 and is wrong: it is proportional
to `Σ b₁` rather than to `b₁`, correct only when `Σ` is a multiple of the
identity. It still satisfies `b′ Σ⁻¹ b = 1` exactly and the SVD completion still
returned `BB′ = Σ` to machine precision, so no internal consistency check could
see it. On a DGP with true `b₁ = [1, 0.8, −0.5]` it converged, at T = 400,000, to
`[0.919, 1.049, −0.608]`. **If you published a proxy-SVAR IRF from a release
before this fix, re-run it.**

`shock_target_idx` does *not* change the identification — it only selects which
residual column the first-stage F is computed on. The identified shock is
column 0 of `B` regardless.

`first_stage_F` is the Olea–Pflueger effective F, not a Wald F. `summary()`
labels it `WEAK` at or below 23.0 — the published 5%-worst-case-bias cutoff for
a single instrument is 23.1, rounded down in the flag — and below it the
bootstrap bands understate the uncertainty and weak-IV-robust inference is the
honest answer.

Confidence bands default to `bootstrap="mbb"`, the Jentsch & Lunsford (2019,
2022) position-wise centered moving-block bootstrap on joint `(resid, z)` pairs
with default `block_size = min(max(1, T_eff - 1), max(1, int(5.03 * T_eff**0.25)))`.
`bootstrap="iid"` runs an i.i.d. pairs bootstrap (`block_size=1`), and
`bootstrap="wild"` retains the legacy Rademacher wild bootstrap while emitting a
`UserWarning` that residual wild bootstrap does not consistently estimate the
joint `(u_t, z_t)` covariance distribution in proxy SVARs. Subsample proxies
padded with `NaN` on dates where the external instrument is unavailable are
supported natively: the VAR is estimated on the full `T - p` sample while proxy
covariance and first-stage diagnostics use the non-missing instrument dates.

`puremacro.var.svar.svar_proxy` identifies the same shock but puts it in column
`shocked_var` and adds Anderson–Rubin impact sets. It takes the same
`bootstrap=` and `block_size=` arguments with the same default, `"mbb"`; its
band level is `alpha` (`alpha=0.10` is a 90% band).

### Max-share

```python
from puremacro.var.identify import identify_maxshare, maxshare, news_maxshare

res = identify_maxshare(Y, p=4, target_idx=0, max_fev_at=40,
                        horizon=40, n_bootstrap=500, ci=0.68, seed=0)
```

The optimisation is closed form: the impact vector is `chol(Σ) q` where `q` is
the top eigenvector of a symmetric PSD matrix, so there is no search and no
starting value. `max_fev_at` accumulates horizons `0 … max_fev_at − 1`, so
`max_fev_at=1` is impact and a large value is the Barsky–Sims news shock.
`news_maxshare(A_list, Sigma, target_var=..., horizon=40)` is the same engine
with that horizon baked in.

Note the two argument-name breaks from the rest of the subpackage:
`identify_maxshare` uses `n_bootstrap` (not `n_boot`) and defaults to `ci=0.68`
(not `0.9`).

**`MaxShareResult.B` is not a valid structural impact matrix beyond column 0.**
`_complete_B` orthonormalises the remaining columns in the Euclidean metric, so
`B B′ ≠ Σ`. Column 0 is exactly right — it is `chol(Σ) q` — but `fevd` and
`fev_share_at_target` are normalised by `B B′` rather than by `Σ` and are
therefore not the forecast-error variance decomposition of the estimated system.
At `max_fev_at=1` the max-share shock is by construction the whole impact
forecast error of the target variable, so the share is analytically exactly 1.0
— and `fev_share_at_target` reports visibly less. The low-level helper does not
have the problem: it returns `chol(Σ) Q` with a genuinely orthogonal `Q`, so
`B B′ = Σ` to machine precision and the impact share comes back at 1.0. For
shares, go through it:

```python
from puremacro.var import fit_var, fevd
from puremacro.var.identify import maxshare

r = fit_var(Y, p=4)
B = maxshare(r.A_list, r.Sigma, target_var=0, horizon=7)   # == max_fev_at=8
share = fevd(r.A_list, B, 24)[7, 0, 0]
```

`maxshare(..., horizon=h)` and `identify_maxshare(..., max_fev_at=h+1)` return
the same impact column up to its sign — one calls `numpy.linalg.eigh` and the
other `scipy.linalg.eigh`, and the sign of an eigenvector is arbitrary — but the
off-by-one is real.

### Heteroskedasticity: Rigobon and Magnusson–Mavroeidis

`hetero` (Rigobon 2003) takes a binary `regime_indicator` of length `T` or
`T − p` — it slices off the first `p` itself when you give it `T` — and
eigendecomposes `L₀⁻¹ Σ₁ L₀⁻ᵀ`. `variance_ratios` are those eigenvalues, the
across-regime variance ratio of each shock; a ratio near 1 is a shock the regime
break does not separate, and the column is then only as identified as the
neighbouring eigenvalues are distinct. Each regime needs at least `n + 1`
observations or the call raises. Bands come from a moving-block bootstrap with
`block_len` defaulting to `round((T − p)^(1/3))`; `n_boot=0` returns
`lower=upper=None`.

`magmav_svar` (Magnusson–Mavroeidis 2014) finds the break dates itself by
sup-Wald plus BIC over `{0, 1, 2, 3, 4}` breaks. When BIC picks zero breaks
there is no heteroskedasticity to identify from, and the function **warns and
falls back to a plain Cholesky** rather than failing — so check `k_breaks` and
`eu` before reading the IRFs. `eu == (1, 1)` means the impact-matrix optimiser
converged; `(0, 0)` means either zero breaks or non-convergence. It is a
convergence proxy, not the paper's existence-and-uniqueness test, and the
dataclass docstring says so.

### Non-Gaussian

`non_gaussian_svar(Y, p=..., horizon=..., seed=0)` runs FastICA on the whitened
residuals (Lanne–Meitz–Saikkonen 2017) and orders the columns by descending
absolute excess kurtosis, so the most non-Gaussian shock is column 0. It ships
its own falsification: `lr_test` is a likelihood-ratio test against the Gaussian
baseline (keys `stat`, `df`, `p_value`) and `consistency_check` reports
`max_abs_diff` of `B0 B0′` against `Σ_u`. A `p_value` that does not reject
Gaussianity means the identifying assumption is not in the data and the column
ordering is noise. It takes no bootstrap arguments and returns no bands.

### Giacomini–Kitagawa robust bands

Standard sign-restriction output is a posterior under a uniform prior on `Q`,
not the identified set. `gk_robust_bands` separates the two: for each of
`n_var_draws` bootstrap VAR estimates it maps the set with `n_q_per_draw` Haar
draws and takes the min, max and within-set median, then aggregates across VAR
draws. `irf_lower` and `irf_upper` are the *set* endpoints, not a confidence
interval, and are `(H+1, n)` — one named shock. `n_accepted_per_draw` is the
per-VAR-draw acceptance count; VAR draws where nothing was admissible become
NaN rows and drop out of the `nanpercentile`.

`n_var_draws=1` skips VAR uncertainty and gives the point identified set.
`gk_robust_bands_from_gibbs` takes posterior draws instead of the bootstrap, and
the shapes line up with `minnesota_gibbs` exactly:

```python
from puremacro.var import minnesota_gibbs
from puremacro.var.identify import gk_robust_bands_from_gibbs

post = minnesota_gibbs(df, 4, n_draws=1000, burn=500)     # A_draws (D, p, n, n)
res = gk_robust_bands_from_gibbs(post["A_draws"], post["Sigma_draws"],
                                 horizon=20, restrictions={0: [1, 1, 0]},
                                 shock_idx=0, n_q_per_draw=300, ci=0.9)
```

## The result dataclasses

All frozen; all but `HeteroResult` carry a `summary()`. The central estimate is
not called the same thing everywhere, because it is not the same thing
everywhere — a median over rotation draws is not a point estimate:

| function | class | central | bands | notes |
|---|---|---|---|---|
| `cholesky` | `CholeskySVARResult` | `irf_point` | `irf_lower`, `irf_upper` | `n_boot`, `n_fail`, `ci`, `bias_correct` |
| `bq` | `BQSVARResult` | `irf_point` | `irf_lower`, `irf_upper` | rows in `cumulate=` are **cumulated** (default: all) |
| `sign_restrictions` | `SignRestrictionResult` | `irf_median` | `irf_lower`, `irf_upper` | `n_draws`, `n_accepted`, `bayes_draws` |
| `narrative_sign_svar` | `NarrativeSignSVARResult` | `irf_median` (weighted) | `irf_lower`, `irf_upper` | `weights`, `ess`, `restriction_fail_counts` |
| `proxy` | `ProxySVARResult` | `irf_point` | `irf_lower`, `irf_upper` | `B`, `first_stage_F`, `n_proxy_obs`, `bias_correct` |
| `hetero` | `HeteroResult` | `irfs` (= `point`) | `lower`, `upper` (or `None`) | `B`, `variance_ratios`, `fevd` |
| `identify_maxshare` | `MaxShareResult` | `irfs` | `irf_lower`, `irf_upper` (or `None`) | `B`, `q`, `fevd`, `fev_share_at_target` |
| `magmav_svar` | `MagMavSVARResult` | `irf_point` | `irf_lower`, `irf_upper` | `variance_change_dates`, `k_breaks`, `eu` |
| `non_gaussian_svar` | `NonGaussianSVARResult` | `irf` | — | `B0`, `Q`, `kurtosis`, `lr_test` |
| `sign_zero` | `SignZeroResult` | — | — | `success`, `B0`, `Q`, `n_draws_used` |
| `gk_robust_bands` | `GKRobustBandsResult` | `irf_median` | `irf_lower`, `irf_upper` | all `(H+1, n)` |
| `mean_group_svar` | `PanelSVARResult` | `irf_mean` | `irf_lower`, `irf_upper` | `country_irfs` is `(N, H+1, n, n)` |
| `favar` | `FAVARResult` | `irf_panel` | `irf_lower_panel`, `irf_upper_panel` | DataFrames, `(H+1, N)` |

Everything not marked otherwise is `(H+1, n, n)`. `HeteroResult` lives in
`identify/hetero.py`, not `identify/_results.py`, and carries `irfs` and `point`
as two names for the same array.

## Bootstrap bands, and what happens to a draw that fails

A bootstrap draw of a VAR can produce a `Σ_b` that is not positive definite, or
a long-run matrix that is singular, or an optimiser that will not converge.
There is no correct answer to what to do with such a draw, and the schemes here
do not all do the same thing. Three conventions are in use, and only one of them
tells you it happened.

| scheme | resampling | a failed draw |
|---|---|---|
| `cholesky`, `bq`, `identify_maxshare` | recursive residual | **dropped**; warns above 5%; raises if all fail |
| `magmav_svar` | regime-preserving residual | dropped; warns above 5%; NaN bands if all fail |
| `proxy`, `svar_proxy` | moving block of `(u, z)` pairs | **dropped**; warns above 5%; raises if all fail |
| `hetero` | moving block, regime label travels with its residual | **dropped**; warns above 5%; raises if all fail |
| `favar` | recursive residual | replaced by the point IRF, silently |
| `gk_robust_bands` | recursive residual | NaN row, excluded by `nanpercentile` |
| `bootstrap_bands` | your choice | NaN draw, excluded by `nanpercentile` |

The drop-and-warn path is the one to trust, and it is stricter than it looks. A
bootstrap `Σ_b` is rejected when the smallest Cholesky pivot falls below `1e-4`
times the largest — roughly `cond(Σ_b) > 1e8` — which is far stricter than
`puremacro._linalg.safe_cholesky`'s general threshold of `1e-7` (`cond > 1e14`).
The reason is stated in `cholesky.py` and is worth repeating: an estimator that
returns wide bands is honest, one that returns narrow bands built on
ill-conditioned draws is silent garbage. LAPACK's `potrf` does not raise on an
ultra-degenerate `Σ_b`; it returns NaN diagonals, so those are caught explicitly
too. `n_fail` is on the result, and `summary()` prints it as a rate.

Where the failed draw is replaced by the point estimate instead, `n_fail` does
not exist and cannot: the bands look fine and are too narrow by however many
draws failed.

### `bootstrap_bands` — bands for an impact matrix of your own

```python
from puremacro.var import bootstrap_bands
from puremacro.var.identify.cholesky import cholesky_factor

out = bootstrap_bands(Y, 4, lambda A_list, Sigma: cholesky_factor(Sigma), 20,
                      n_boot=500, alpha=0.10, method="recursive",
                      band="pointwise")
out["point"], out["lower"], out["upper"], out["draws"]
```

`identify_fn(A_list, Sigma, **id_kwargs) -> B0`. `method` is `"recursive"`,
`"wild"` (Rademacher) or `"block"` (block length `round(T^(1/3))`).
`bias_correct=True` computes the bias-corrected interval of Kilian (1998):
`n_pilot=100` draws estimate the finite-sample bias of the coefficients, which
is subtracted from the estimate that generates the bootstrap samples and from
the estimate on each of them. A correction that would push a root to the unit
circle is scaled down until it does not.

Two things about this function differ from the rest of the page and will bite:

- **It takes `alpha`, not `ci`.** `alpha=0.10` is a 90% band. Everything else in
  `puremacro.var` takes `ci=0.9` for the same thing.
- **`out["point"]` of a pointwise band is the bootstrap median, not the OLS
  estimate.** It is `nanpercentile(draws, 50)`. If you want the point estimate,
  compute it yourself from `fit_var` and your `identify_fn`.

`band="sup-t"` returns simultaneous bands instead (Montiel Olea &
Plagborg-Møller 2019), computed per `(response, shock)` pair across horizons,
and adds `band` and `crit_value` (an `(n, n)` array of per-pair critical values,
NaN where every horizon was degenerate) to the returned dict. Horizons whose
draws are exactly degenerate — the structural zeros a Cholesky impact matrix has
in every draw — collapse to the point rather than studentising `0/0`. It raises
if fewer than 20 draws came back fully finite, since a sup-t critical value
estimated from a handful of draws is not a critical value. The band is
`θ̂ ± c·sd`, centred on the estimate from the sample, and `out["point"]` is that
estimate. Its level is asymptotic: with a root of 0.98, 200 observations and a
nominal 90% band the whole path to `h = 20` was inside 64–76% of the time in a
simulation, and 85–88% with `bias_correct=True`.

### Persistent data: `bias_correct=True`

All bootstrap bands on this page are percentile intervals of re-estimated
coefficients. OLS underestimates large autoregressive roots, and the bootstrap
repeats that bias around an estimate that already has it, so for rates,
inflation or debt ratios the band sits too low beyond the first few horizons.
This is a property of percentile intervals in small samples (Kilian 1998), not
of one scheme. `cholesky_svar`, `proxy_svar` and `bootstrap_bands` accept
`bias_correct=True`; the default stays the uncorrected interval.

```python
from puremacro.var.identify import cholesky

res = cholesky(Y, p=4, horizon=20, ci=0.9, bias_correct=True, n_pilot=500)
```

In 400 simulated samples of a bivariate VAR(2) with 200 observations, a nominal
90% band covered the true response of the second variable this often:

| largest root | `bias_correct` | `h = 4` | `h = 12` | `h = 20` |
|---|---|---|---|---|
| 0.98 | `False` | 0.87 | 0.50 | 0.39 |
| 0.98 | `True` | 0.89 | 0.87 | 0.89 |
| 0.80 | `False` | 0.88 | 0.74 | 0.77 |
| 0.80 | `True` | 0.90 | 0.91 | 0.92 |

`irf_point` is the OLS estimate in both cases, so at long horizons it can lie
near the lower edge of the corrected band.

## FAVAR

Bernanke, Boivin & Eliasz (2005), for when the three variables that fit in a VAR
are not the three variables you care about. Principal components summarise a wide
informational panel, the VAR is run on `[policy, factors]`, and the responses are
projected back onto every series in the panel through the loadings.

```python
from puremacro.var import favar

res = favar(panel_df, policy_series, n_factors=3, p=2, horizon=20,
            n_boot=200, ci=0.90, seed=42)
res.irf_panel["unemployment"]        # (H+1,) response in the series' own units
res.explained_variance_ratio         # (K,) share of panel variance per factor
print(res.summary())
```

`panel_data` is `(T, N)` — a DataFrame keeps its column names, an ndarray gets
`Var_1 … Var_N`. The panel is standardised, factors are extracted by SVD and
scaled by `sqrt(T)`, then orthogonalised against the policy series; the state
vector is `Z = [Y, F̃]` of dimension `1 + K` and the policy shock is shock 0 of a
Cholesky on `Z`, which is what makes ordering the policy variable first the
identifying assumption. `irf_panel` is returned in the **original units** of each
series — the normalised responses are multiplied back by each column's standard
deviation — so the columns are directly readable and directly plottable.

Three limits worth knowing before quoting a FAVAR number:

- **Demean the policy series before passing it.** Both the factor
  orthogonalisation and the loading regression run through the origin with no
  intercept, while the panel has been standardised to mean zero, so the mean you
  leave in changes both. The VAR on `Z` does carry a constant, so the policy
  variable's *own* response is unaffected to machine precision — which is
  exactly why this is easy to miss. On a synthetic 20-series panel, adding a
  constant 4.0 to a unit-standard-deviation policy series moved panel impulse
  responses by as much as the largest response itself and left `irf_policy`
  unchanged.
- **Failed bootstrap draws are replaced by the point IRF**, so `irf_lower_panel`
  and `irf_upper_panel` are too narrow by however many draws failed, with
  nothing recording how many.
- The factors are principal components of the **whole** panel, not of the
  slow-moving block. BBE's identification uses the slow/fast split; this is the
  simpler variant, and the orthogonalisation against `Y` is doing all the work of
  separating the policy instrument from the factors.

## Panel VAR

Canova–Ciccarelli mean-group: one SVAR per country, IRFs averaged across
countries, bands from the **cross-country** distribution rather than from any
bootstrap. The bands therefore describe heterogeneity across countries, not
sampling uncertainty within one — which is the right object for "does this shock
do the same thing everywhere" and the wrong one for "is this response
significant".

```python
from puremacro.var.identify import mean_group_svar

res = mean_group_svar({"USA": Y_us, "DEU": Y_de, "ESP": Y_es},
                      p=4, horizon=20, identification="cholesky", ci=0.9)
res.irf_mean                 # (H+1, n, n)
res.country_irfs             # (N, H+1, n, n)
res.country_ids              # ('DEU', 'ESP', 'USA') — SORTED, not insertion order
```

**`country_ids` is `tuple(sorted(panel_data))`.** `country_irfs[i]` is the
country at `country_ids[i]`, which is not the order you passed the dict in.
Always index through `country_ids`.

The canonical version supports `identification="cholesky"` and `"bq"` only, and
raises `ValueError` naming the alternatives for anything else — schemes that
need per-country bootstrap kwargs are better run per country against their own
module. All countries must share `n`; `T_i` may differ.

There is a second, older `mean_group_svar` in `puremacro.var.panel`. It accepts
`"proxy"` and `"rigobon"` as well, substitutes a zero IRF with a warning when a
country fails instead of raising, returns `country_ids` as a **list in insertion
order**, and names its band fields `irf_lo` / `irf_hi` rather than
`irf_lower` / `irf_upper`. Two things its docstrings claim and its code does not:
the dataclass says `(n, n, H+1)` where the code returns `(H+1, n, n)` like
everything else, and the module header advertises a `"maxshare"` scheme the
dispatch table has no entry for (it raises `KeyError`). Prefer the `identify`
version unless you need `proxy` or `rigobon` across a panel.

`peak_summary` and `peak_distribution` turn a dict of per-country
`{"point", "lo", "hi", "n_obs"}` into one row per country — peak horizon and
value, `irf_4` / `irf_8` / `irf_16`, and the accumulated response at h=16 — for
forest plots across countries. `peak_lo` and `peak_hi` are the band bounds *at*
the peak horizon and are explicitly **not** a confidence interval on the argmax,
which has a non-standard sampling distribution.

## Not on this page

`puremacro.var` also ships `bvar` (Minnesota prior as dummy observations, NIW
Gibbs), `vecm`, `tvp` (time-varying parameters), `regime` (Markov-switching,
threshold, TVECM, generalised IRFs) and `diagnostics` (`granger_causality`,
`block_exogeneity`). Check their shapes rather than assuming: `regime.girf`
shocks one equation at a time, so `girf_by_regime` is `(K, S, H+1, n)` — `K`
starting regimes by `S` shock sizes — and `girf_pooled` is `(S, H+1, n)`, not
`(H+1, n, n)`.

The Minnesota BVAR has two posteriors, and they differ in what the
cross-variable factor λ₂ can do. `minnesota_posterior` solves one
Theil–Goldberger mixed regression per equation, so λ₂ (default 0.5) is
honoured; it returns the posterior mean only. `minnesota_gibbs`,
`minnesota_optimal_lambda` and the marginal likelihood behind it use the
conjugate Normal–inverse-Wishart prior, built from the dummy observations of
Bańbura, Giannone and Reichlin (2010, eq. 5): own first lags centred on 1,
prior sd `λ₁ σ_i / (k^λ₃ σ_j)`. Its covariance `Ψ ⊗ Ω₀` gives every equation
the same prior shape, so it can only encode λ₂ = 1 — the paper imposes the
prior "under the condition that ϑ = 1" (ECB WP 966, p. 11). These functions
default to λ₂ = 1 and warn, then use 1, for any other value; at λ₂ = 1 the
exact Gibbs posterior mean (`A_mean`) equals `minnesota_posterior`'s. In
puremacro 4.3.0 and earlier their dummy block centred the own first lag of
every variable except the last one on λ₂ (0.5 by default) instead of 1, so the
posterior depended on the column order.
