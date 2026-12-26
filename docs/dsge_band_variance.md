> 🇬🇧 English · 🇪🇸 [Español](es/dsge_band_variance.md)

# Which shocks drive the business cycle?

A persistent shock can dominate long-run variation while a transitory shock
accounts for most short cycles. Use `band_variance_decomposition` to ask how
much **stationary variance** each structural shock generates at a given cycle
length. A forecast error variance decomposition (FEVD) answers a separate
question about uncertainty at a given forecast horizon.

## A quarterly example

Suppose output is the sum of a persistent supply component and a transitory
demand shock. The supply innovation has half the standard deviation of the
demand shock. This is an illustrative calibration.

```python
import numpy as np
from puremacro import dsge

model = dsge.load_mod("""
var output trend;
varexo supply demand;
model(linear);
    output = trend + demand;
    trend = 0.95 * trend(-1) + supply;
end;
shocks;
    var supply; stderr 0.5;
    var demand; stderr 1;
end;
""")

result = model.band_variance_decomposition()
print(result.shares.loc["output"].round(4))
print(result.band_share.loc["output"].round(4))

# Restrict the display to cycles lasting 6–32 quarters.
cycle = dsge.band_variance_decomposition(model, {"cycle": (6, 32)})
print(cycle.to_frame().loc["output"])

# Check the denominator and the sum across frequencies.
np.testing.assert_allclose(cycle.total_variance["output"], 1 + 0.5**2 / (1 - 0.95**2))
np.testing.assert_allclose(result.band_variance.loc["output"].sum(),
                           cycle.total_variance["output"])
```

| Cycle length in quarters | Supply share within band | Demand share within band | Band share of output variance |
|---|---:|---:|---:|
| 2–6 | 9.80% | 90.20% | 20.74% |
| 6–32 | 55.90% | 44.10% | 17.23% |
| 32–∞ | 97.17% | 2.83% | 62.03% |

Supply accounts for **55.90% of business-cycle variance**. The business
cycle itself accounts for **17.23% of output variance**. Multiplying the two
gives the fraction of all output variance due to supply shocks at those
frequencies, about 9.63%.

## Choose periods and read the results

- Periods use the model's time step. For monthly data, use
  `{"cycle": (18, 96)}` for the same calendar span as 6–32 quarters.
  Periods start at 2 and may extend to `np.inf`. Bands may touch or leave
  gaps. Overlaps are rejected.
- `contributions` gives variances in squared model units, indexed by
  variable and band with shocks in columns. Summing each row gives
  `band_variance`. Dividing the row by its sum gives `shares`.
- `band_share` divides each band variance by `total_variance`, the
  unconditional variance over **all** frequencies even when bands are
  omitted. All shares are fractions. A zero denominator yields NaN and
  a warning. `to_frame()` returns one row per variable, band and shock.
- A solved model uses its declared innovation covariance or unit variances.
  Standalone `DynareDR` rules use unit innovations and `SWResult` uses the
  SW07 calibration. Correlated shocks require an explicit orthogonal model.
  Passing `sigma=0.5` or `sigma={"supply": 0.5, "demand": 1}` replaces the
  covariance with independent innovations of those standard deviations.
  Omitted names get 1.

## Timing and numerical checks

For $x_{t+1}=Ax_t+Bu_t$ and $y_t=Cx_t+Du_t$, the transfer matrix is
$H(\omega)=C(e^{i\omega}I-A)^{-1}B+D$. Under Klein timing the reported
state is predetermined. Dynare reports the updated state. PureMacro uses
the model's own loadings, including contemporaneous effects on controls.
Shock $j$ with standard deviation $\sigma_j$ contributes

$$
\frac{\sigma_j^2}{\pi}
\int_{2\pi / P_{\max}}^{2\pi / P_{\min}}
|H_{ij}(\omega)|^2\,d\omega
$$

to variable $i$. This is an ideal two-sided frequency band, as in
`theoretical_moments(bandpass_filter=...)`. The latter's `fevd` field
still reports unfiltered forecast errors. A finite-sample Baxter–King
filter applied to a simulation approximates the ideal band.

The method requires a first-order stationary solution. Roots of modulus
at least $1-10^{-7}$ are rejected. Discrete Lyapunov equations give the
unconditional totals. For partial bands, Gauss–Legendre integration splits
the interval near persistent real or complex roots. A 64-node estimate
per panel is checked against 128 nodes. A complete partition must recover
each shock's unconditional contribution. The tolerance is $10^{-8}$
relative plus $10^{-13}$ times that variable's largest unconditional
shock contribution to allow for roundoff. The checks can detect disagreements
but cannot guarantee accuracy. A failed check or more than 65,536
nodes per integration pass raises an error.

[Build and solve a DSGE model](dsge_build.md)
