> 🇬🇧 English · 🇪🇸 [Español](es/dynare_policy.md)

# Should a central bank promise to make up for past inflation?

[Download the notebook](tutorials/dynare_policy.ipynb) · [Dynamic models](dynamic_models.md)

Compare a simple feedback rule with commitment in a New Keynesian economy. Both experiments use the same [Dynare language](https://www.dynare.org/manual/the-model-file.html), private equations and cost shock. One macro switch changes what the central bank can promise. All responses are derived from the policy matrices. No time series is drawn.

## 1. Choose the feedback coefficient

Let \(\pi_t\) denote inflation and \(x_t\) the output gap. Firms set prices according to
\(\pi_t=\beta E_t\pi_{t+1}+\kappa x_t+u_t\), with \(u_t=\rho u_{t-1}+e_t\).
A restricted central bank can choose only \(f\) in \(x_t=-f\pi_t\).
Its loss is \(\mathrm{Var}(\pi)+w\mathrm{Var}(x)\).

The file `policy_rules.mod` ships with PureMacro. The `optim_weights` block defines the loss, `osr_params` names the coefficient to vary and `osr` asks for the optimum. The list `pi x` following the command selects the reported series. It does not change the loss. Use the filename in place of `source` for your own study.

```python
from importlib.resources import files
import numpy as np
import puremacro as pm

source = files("puremacro.dsge").joinpath("_references/policy_rules.mod")
print(source.read_text(encoding="utf-8"))
simple = pm.dynare(source)
rule = simple.osr
assert rule.converged
print(rule.optimal_params)
print(rule.variance_table)
print(rule.loss_initial, rule.loss_opt)
```

A stronger reaction raises the variance of the output gap while lowering that of inflation. The optimal loss falls by about 16 percent relative to the initial rule. An optimizer can report convergence near a flat objective. Here the model lets us verify the optimum analytically.

## 2. Check the solution without an optimizer

Write \(a=1-\beta\rho\). Substitution gives \(\pi_t=u_t/(a+\kappa f)\), so the stationary loss is
\[
L(f)=\frac{\sigma_e^2}{1-\rho^2}\frac{1+w f^2}{(a+\kappa f)^2}.
\]
Differentiation gives \(f^*=\kappa/(w a)\). Compare both the coefficient and the loss with the numerical result.

```python
beta, rho, kappa, w = .99, .5, .15, .25
a = 1 - beta*rho
feedback = kappa/(w*a)
loss = .1**2/(1-rho**2)*(1+w*feedback**2)/(a+kappa*feedback)**2
np.testing.assert_allclose(rule.optimal_params["feedback"], feedback, rtol=2e-6)
np.testing.assert_allclose(rule.loss_opt, loss, rtol=1e-10)
print(feedback, loss)
```

The optimum is about 1.18812. Try doubling the weight on the gap. Predict how the coefficient will change before solving.

```python
alternative = pm.dynare(source, params={"weight": 2*w})
np.testing.assert_allclose(alternative.osr.optimal_params["feedback"], feedback/2, rtol=2e-6)
```

## 3. Allow commitment

The `RAMSEY` branch omits the feedback equation. The bank maximizes the discounted sum of `planner_objective`, a negative quadratic. `ramsey_model` adds first-order conditions with Lagrange multipliers for the private constraints. `stoch_simul(order=1,...)` computes responses around zero with initial multipliers of zero.

```python
commit = pm.dynare(source, defines={"RAMSEY": 1})
print(commit.ramsey.planner_foc())
responses = commit.invocations[-1].selected_result.irfs
pi, x = responses["pi_e"], responses["x_e"]
print(pi.head(4), x.head(4))
print(simple.stoch_simul.irfs["pi_e"].head(4))
np.testing.assert_allclose(pi + (w/kappa)*(x-x.shift(fill_value=0)), 0, atol=1e-12)
```

The final line tests the commitment criterion
\(\pi_t+(w/\kappa)(x_t-x_{t-1})=0\).
Even when the shock has subsided, promised future output gaps affect current expectations. Compare the signs of inflation after a few quarters. The bank can commit to below-target inflation following the initial overshoot. Compare the profiles directly. `rule.loss_opt` is the stationary loss under a simple rule, and the response starting at date zero is conditional on a single innovation.

## 4. What can be ported?

- Use `optim_weights` with diagonal nonnegative weights, `osr_params` and a single final first-order `osr`. A baseline `stoch_simul` or diagnostics can precede it. With `osr_params_bounds` use `opt_algo=1` for a constrained search and start at a feasible point. The native implementation uses SciPy SLSQP for that setting. Omitting `opt_algo` or choosing `7` uses Nelder–Mead. Check the actual algorithm under `invocations[-1].effective_options["optimizer"]`. Other Dynare optimizer numbers, covariance targets and utility-based second-order OSR are outside this subset.
- For ordered `ramsey_model` use zero-centered `model(linear)` constraints with fewer equations than endogenous variables. Supply a concave current-period quadratic objective and an explicit discount parameter or number. Use only first-order `stoch_simul` commands following it. Nonlinear welfare, conditional steady-state files, explicit instrument lists and `evaluate_planner_objective` are unsupported in this route.
- The two branches were checked independently with Dynare 7.2 and Octave 11.3. Across eight dates for inflation and the gap, maximum absolute differences were below `1.1e-7` for the optimized rule and `1.5e-16` for commitment. The loss difference was below `6e-15`. Dynare's response date 1 corresponds to `h=0` here. The source repository contains `tools/reference_validation/export_dynare_policy_rules.py` and the reference values. These checks cover the bundled program only.
