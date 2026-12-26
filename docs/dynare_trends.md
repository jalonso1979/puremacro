> 🇬🇧 English · 🇪🇸 [Español](es/dynare_trends.md)

# Capital accumulation with a moving technology trend

[Download the notebook](tutorials/dynare_trends.ipynb) · [Dynamic models](dynamic_models.md)

A firm retains 90 percent of its capital and invests one unit of current technology each period. If technology grows faster, does its capital stock per unit of technology rise or fall? Run a Dynare model written in levels and verify the answer analytically. The exercise uses a deterministic steady state and impulse responses. No observations are required.

## 1. Keep the equations in levels

The [Dynare model-file manual](https://www.dynare.org/manual/the-model-file.html) defines `trend_var(growth_factor=g) A` with \(g_t=A_t/A_{t-1}\). The declaration `var(deflator=A) k` tells the solver to express capital in units of current technology. The source still contains \(K_t=0.9K_{t-1}+A_t\). The stationary variable `ratio` gives a direct check.

```python
from importlib.resources import files
import numpy as np
import puremacro as pm

source = files("puremacro.dsge").joinpath("_references/trend_growth.mod")
print(source.read_text(encoding="utf8"))
report = pm.dynare.inspect(source)
assert report.exit_code == 0, report.summary()
run = pm.dynare(source)
assert run.check.is_determinate
print(run.steady)
```

The reported `k` is \(k_t=K_t/A_t\). Dividing last period's stock by today's technology gives \(k_{t-1}/g_t\). The stationary equation is \(k_t=0.9k_{t-1}/g_t+1\). Thus at 2 percent growth the capital intensity is \(1/(1-0.9/1.02)=8.5\). These levels also determine what belongs in a `steady_state_model` block.

## 2. Check the impact response

The innovation raises gross growth by 0.01. A growing denominator dilutes the inherited stock. At impact the first-order response is \(-0.9\bar k\,0.01/\bar g^2\). The next cell reconstructs all response dates using the linearized recursion. PureMacro indexes impact at zero.

```python
g = 1.02
k = 1 / (1 - .9/g)
irfs = run.stoch_simul.irfs
np.testing.assert_allclose(run.steady[["k", "ratio"]], k)
response = []
previous = 0.
for h in range(len(irfs["k_e"])):
    previous = (.9/g)*previous - (.9*k/g**2)*.01*.6**h
    response.append(previous)
np.testing.assert_allclose(irfs["k_e"], response, atol=1e-12)
np.testing.assert_allclose(irfs["ratio_e"], response, atol=1e-12)
print(irfs["k_e"].round(6))
```

The impact response is about −0.07353. Can a negative response of intensity be consistent with rising capital in levels? The level law gives a positive change in current investment after a positive technology innovation. Intensity falls because the inherited stock is measured against a larger denominator.

## 3. Change growth without rewriting the model

```python
faster = pm.dynare(source, params={"gross": 1.04})
np.testing.assert_allclose(faster.steady.k, 1/(1-.9/1.04))
assert faster.steady.k < run.steady.k
print(faster.steady)
```

To apply the same workflow to the original `schorfheide_2000_nonstationary.mod` from Dynare 7.2, pass its path to `pm.dynare`. Its price deflator is `M(-1)/A`. When normalizing current technology and money to one, yesterday's money becomes \(1/g^M_t\). Tomorrow's copy of this deflator becomes \(1/g^A_{t+1}\). The same timing rule applies within model-local definitions.

## 4. Check the limits

- Declare each growth input before its trend and each trend before its deflator. Use `log_trend_var(log_growth_factor=g) L` with `var(log_deflator=L) x` for an additive trend. A lag then subtracts current log growth. Supply growth in the correct units and keep gross growth positive.
- The parser checks that the trend factors of sums agree and additive trends cancel. It handles products, quotients and powers weighted by polynomials in parameters. Complicated identities can require algebraic rewriting. Growth inputs must use parameters or contemporaneous stationary variables. Use `model;` without `linear`, combined `var(log,...)` options or a planner objective. The supported range is 64 periods in either direction.
- For a nonlinear payoff two periods ahead, forecasting its factors separately can lose conditional covariance. PureMacro forms an auxiliary forecast of the joint expression. Expect auxiliary names to differ between engines. Compare the original economic variables.
- The script `tools/reference_validation/compare_dynare_trends.py` checks 770 entries for the unchanged Schorfheide example against Dynare 7.2. It covers steady levels, second-order theoretical means, covariance, autocorrelations through lag five and long-run variance shares. The maximum absolute difference was below `1.7e-12`. Higher-order impulse responses use different averaging conventions and are excluded.
