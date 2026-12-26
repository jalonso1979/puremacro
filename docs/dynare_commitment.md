> 🇬🇧 English · 🇪🇸 [Español](es/dynare_commitment.md)

# Monetary policy under commitment

[Download the notebook](tutorials/dynare_commitment.ipynb)

A planner chooses a policy instrument subject to the private sector's equilibrium conditions. If those conditions contain expectations, the planner inherits promises from previous dates. How do they affect the response to a shock?

## Check the timing of the multipliers

The private equation below links today's output gap to its lag, its expected future value and the instrument. The planner dislikes variation in both the gap and the instrument. One omitted policy equation leaves one instrument free.

```python
import numpy as np
from puremacro.dsge import read_commitment

source = """
var x i;
varexo u;
parameters b a q;
b=.95; a=.4; q=.2;
model;
 x=a*x(-1)+q*x(+1)+i+u;
end;
shocks; var u=.04; end;
planner_objective -(x^2+2*i^2)/2;
ramsey_model(instruments=(i), planner_discount=b);
stoch_simul(order=1,irf=12) x i;
evaluate_planner_objective;
"""
plan = read_commitment(source)
print(plan.policy)
print(plan.irfs["i_u"][:3])
```

Write the private constraint as left side minus right side and add it to utility with multiplier \(m_t\). Optimality with respect to the instrument gives \(m_t=-2i_t\). For the gap, the current derivative also receives contributions from yesterday's expectation and tomorrow's lag.

\[
  -x_t + m_t - (q/b)m_{t-1} - ab E_t m_{t+1} = 0.
\]

```python
x, i = plan.irfs["x_u"], plan.irfs["i_u"]
m = -2*i
residual = -x[:-1] + m[:-1] - (.2/.95)*np.r_[0., m[:-2]] - .4*.95*m[1:]
np.testing.assert_allclose(residual, 0., atol=1e-12)
```

The first entry measures impact. The shock has standard deviation 0.2 and the initial multiplier deviation is zero. Each column of `plan.policy` refers to a lagged state. The rows include the instrument and the multipliers. The columns of `plan.impact` refer to unit innovations. Impulse responses use a Cholesky factor in declared shock order.

## Follow the commands in source order

Reuse the model in `source` above. The first program asks only for analytical results. The second one adds an explicit sample request. Inspect it before choosing the theoretical route.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import puremacro as pm

with TemporaryDirectory() as folder:
    path = Path(folder) / "commitment.mod"
    path.write_text(source)
    run = pm.dynare(path)
    policy, simulation, welfare = run.invocations
    assert welfare.command == "evaluate_planner_objective"
    assert simulation.result.simulated_moments is None
    print(simulation.selected_result.theoretical_moments.covariance)
    print(welfare.result["unconditional"], welfare.result["conditional"])

    path.write_text(source.replace("irf=12", "irf=12,periods=500"))
    report = pm.dynare.inspect(path)
    assert report.issues[0].code == "COMMITMENT_SAMPLE"
    theory = pm.dynare.theoretical(path)
    assert theory.requested_periods == 500
    assert theory.results.invocations[1].effective_options["periods"] == 0
    print(theory.omissions)
```

Each invocation records its source line, requested variables, explicit options and effective options. The full decision rule retains all lagged multipliers. The selected results show the variables named after `stoch_simul`. The first-order moments include covariance, correlations through lag five and variance shares by shock. For variables with absolute variance at most `1e-12`, the correlation tables follow Dynare's display cutoff and show missing entries. PureMacro also withholds variance shares for those variables to avoid reporting shares driven by numerical noise. The covariance and impulse responses retain full precision. A zero IRF horizon produces no responses.

When the source requests `evaluate_planner_objective`, its invocation returns discounted welfare in `unconditional` and two conditional entries, `steady_initial_multiplier` and `zero_initial_multiplier`. These conditional values hold the private state at its steady level and vary only the inherited promises. The solution exposes the same values in `planner_objective_value`. The command sequence contains no evaluation entry when that command is absent.

## Solve a nonlinear example

Consider \(x=\exp(i)+u\) with period utility \(\log(x)-i^2/2\). At zero shock, substitution gives \(i-i^2/2\), so the optimal instrument is one. Give the solver an initial guess of zero.

```python
problem = """
var x i;
varexo u;
model; x=exp(i)+u; end;
steady_state_model; x=exp(i); end;
initval; i=0; end;
shocks; var u; stderr .2; end;
planner_objective log(x)-i^2/2;
ramsey_model(instruments=(i), planner_discount=.9);
stoch_simul(order=1,irf=3) i;
"""
solution = read_commitment(problem)
np.testing.assert_allclose(solution.steady[["x", "i"]], [np.e, 1.])
np.testing.assert_allclose(solution.irfs["i_u"][0], -.2/np.e)
print(solution.max_steady_residual, solution.max_policy_residual)
```

The conditional steady-state formula supplies a starting point. The solver jointly determines the private levels, instruments and multipliers. It differentiates the nonlinear first-order conditions, including the constraint curvature weighted by the steady multipliers. A generalized Schur decomposition solves the local decision rule. The residuals check stationarity and the linearized equations. These checks cannot certify a global welfare maximum.

## Compare the two New Keynesian examples

Pass either unchanged Dynare 7.2 file under `examples/optimal_policy/` to `read_commitment(path)`. The default branch of `nk_ramsey_osr.mod` uses an inline conditional steady state. The file `nk_ramsey_steady_file.mod` uses its companion `_steadystate.m`. Keep both files in the same directory. Only the recognized parameter, instrument and output transfers surrounding scalar assignments are translated. No host interpreter runs.

Both source files ask for 500 simulated periods. Full replay stops at `COMMITMENT_SAMPLE`. Use `pm.dynare.theoretical(path)` to obtain the original command locations, analytical moments and welfare. The original request remains in `results.invocations[1].explicit_options`. With the optional `Estimation_under_Ramsey=1` switch, the theoretical route also reports the omitted `datatomfile` export and all subsequent estimation statements. No sample is exported or fitted. This theoretical reader records `requested_periods=500` and generates no observations. For independent validation, separate Dynare 7.2 copies changed only `periods=500` to `periods=0`. Both comparisons covered all 12 private levels, 11 multipliers, 120 selected impulse responses and three first-order welfare entries. The largest absolute differences were below \(8\times10^{-15}\) for levels and multipliers, \(9\times10^{-17}\) for responses and \(8\times10^{-15}\) for welfare.

The steady flow `planner_objective` is approximately −0.511572. The discounted value `steady_value` is −51.157178, equal at first order to unconditional welfare and conditional welfare with steady initial multipliers. Resetting inherited multipliers to zero gives `zero_multiplier_value` of −51.128743. To remove the monopoly distortion in the inline example, pass `defines={"Efficent_steady_state": 1}`, preserving the spelling of the source switch. The two values then coincide at −50.

To repeat the comparison from a checkout, set `DYNARE_72_EXAMPLES` to the original examples directory and run `python -m pytest -m reference tests/test_dsge/test_dynare_commitment.py`. The test checks file hashes before comparing against `tests/fixtures/dynare_commitment.json`.

For a fresh comparison, set `DYNARE_MATLAB` to the Dynare 7.2 `matlab` directory and put `octave-cli` on the executable search path. From the checkout root run the following command.

```bash
PYTHONPATH=. python tools/reference_validation/compare_dynare_commitment.py \
  "$DYNARE_72_EXAMPLES" --matlab "$DYNARE_MATLAB" --out commitment.json
```

The script checks the hashes of both original programs, the conditional steady-state file and the two zero-period copies. Dynare runs only the reviewed analytical copies in temporary directories. The comparison reads the solved levels from `oo_.dr.ys`. In addition to the 23 levels and multipliers, 120 impulse responses and three welfare values per program, it checks six means, 36 covariance entries and 80 lagged correlations. Annualized inflation and log hours are fully stabilized, so their correlations are undefined and excluded. The largest error across the defined lagged correlations was below \(2\times10^{-14}\).

Use one first-order `stoch_simul`, explicit instruments, a planner discount strictly between zero and one, smooth constraints and a current-period objective. The augmented system may contain one lead, one lag and current innovations with positive definite covariance. The reader rejects estimation, arbitrary scripts, higher orders and alternative policy branches.
