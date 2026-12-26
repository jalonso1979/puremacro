> 🇬🇧 English · 🇪🇸 [Español](es/dsge_recursive_mod.md)

# Solve a Dynare model by global time iteration

An ordinary `.mod` file already contains the resource constraint, the Euler
equation and the shock process. A short PureMacro companion can supply their
roles and timing. Keep the original equations in the Dynare file. The
companion belongs to PureMacro and leaves the model available for local
perturbation or deterministic transition experiments.

## A saving policy with an exact reference

The installed examples `puremacro/dsge/_references/recursive_growth.mod` and
`recursive_growth.pm` include this model with a steady state and a local
simulation request. Use `read_mod` on the first file for perturbation and
`solve_recursive_mod` on the second for the global policy.

Households observe inherited capital and current log productivity before
choosing saving. Output equals consumption plus saving. With full depreciation
and log preferences the exact policy is \(k_t=\alpha\beta y_t\).
Substituting this policy into the Euler equation cancels future output,
so the formula also holds for persistent productivity.

Run the two blocks in sequence. The first defines the two input texts.
The identity order in the companion puts production before
resources, because computing consumption requires output first.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from puremacro.dsge import audit_policy, read_recursive_mod, solve_recursive_mod

source = """
var y c k a;
varexo e;
parameters alpha beta rho;
alpha=.33; beta=.95; rho=.5;
model;
  [name='resources'] c+k=y;
  [name='production'] y=exp(a)*k(-1)^alpha;
  [name='Euler'] 1/c=beta*alpha*y(+1)/(k*c(+1));
  [name='productivity'] a=rho*a(-1)+e;
end;
shocks; var e; stderr .02; end;
"""

companion = """
use "growth.mod";
recursive;
  observe k(-1), a;
  choose k;
  identities production, resources;
  expect Euler;
  innovation productivity, gaussian(e);
  domain k(-1)=[.08,.35];
  domain a=[-.15,.15];
  feasible c>0, k>0;
  initial k=.16;
end;
solve(method=time_iteration);
"""
```

The second block writes the two files in a temporary directory and loads the
equations without solving a steady state. It solves
the expected residual equation on a grid, then checks the result against
the analytical policy on a separate grid including off-node points.

```python
with TemporaryDirectory() as directory:
    root = Path(directory)
    (root / "growth.mod").write_text(source)
    path = root / "growth.pm"
    path.write_text(companion)
    problem = read_recursive_mod(path)
    solution = solve_recursive_mod(path, orders=(8, 4), tol=1e-8, strict=True)

a, b = np.meshgrid(np.linspace(.08, .35, 25), np.linspace(-.15, .15, 23))
points = np.column_stack((a.ravel(), b.ravel()))
reference = .33 * .95 * np.exp(points[:, 1]) * points[:, 0]**.33
np.testing.assert_allclose(solution(points)[:, 0], reference, atol=8e-6, rtol=0)
print(np.max(abs(solution(points)[:, 0] - reference)))
audit = audit_policy(problem, solution, points, tol=1e-4)
assert audit.passed
print(audit.summary())
```

On a 25 by 23 evaluation grid, the largest absolute saving error was
about 0.00000118 and the largest absolute Euler residual was about 0.0000270.
These numbers describe this calibration and numerical setup.

The initial policy sets saving to 0.16 at every node. A Python
`initial_policy=` argument can replace the constant policy with any of the
forms accepted by [time iteration](dsge_global.md). For a single compiled
snapshot, call `solve_time_iteration(problem, initial_policy, ...)` directly.
The two file entry points each load their own snapshot. The source hashes,
parameter values and mapping from innovation equations to shocks appear
in `problem.metadata`.

## What the declarations mean

| Declaration | Meaning |
| --- | --- |
| `use "growth.mod";` | Load a local file relative to the companion, or to `base_dir=` for a supplied directory. Inline text defaults to the working directory. |
| `observe k(-1), a;` | Use the previous stock and current observed process value as the state, in this order. Use the model’s normalized end-of-period stock timing. |
| `choose k;` | Choose current saving. List multiple controls in policy order. Tomorrow’s inherited capital equals today’s saving. |
| `equation resources = "goods market";` | Use a companion alias for a Dynare equation with a long name. A quoted name must match exactly. For an untagged equation, use `equation_1` directly or give the first row an alias with `equation resources = 1;`. |
| `identities production, resources;` | Each named equation must determine exactly one new current variable by addition or subtraction, as in `c+k=y`. The compiler evaluates the original identity after reconstruction. |
| `expect Euler;` | List one equation per control. Integrate the entire left-minus-right residual over future innovations, including the future policy. |
| `innovation productivity, gaussian(e);` | Advance the current observation with tomorrow’s draw of `e` and today’s endogenous values. For example, `a=rho*a(-1)+e` implies \(a_{t+1}=\rho a_t+e_{t+1}\). |
| `domain k(-1)=[.08,.35];` | Supply finite increasing limits for every observed coordinate. |
| `feasible c>0, k>0;` | Check current variables against numeric literals using `>`, `>=`, `<` or `<=`. These conditions reject inadmissible trials. |
| `initial k=.16;` | Supply one numerical starting value per control, or provide a policy in Python. |

For a closed box constraint, declare `bounds k=[0,.35];`. Add
`complementarity Euler, k;` to impose the lower-bound condition of a
nonnegative expected residual, the upper-bound condition of a nonpositive
expected residual, and equality in the interior. Check the sign of the
original equation. Without a pairing, box bounds restrict feasible controls
and the expected equation remains an equality everywhere.

## Scope and evidence

- Assign each dynamic equation once. A companion can use a name tag, a
  generated name or a unique alias. Indices start at one after macro
  expansion and exclude `[static]` rows. Check the indices after reordering
  equations. The parser expands model-local variables in the Dynare source.
  The companion accepts semicolon-terminated declarations, `//` and `%` line
  comments, and an optional final `solve(method=time_iteration);`.
  Choose [perturbation, time iteration or projection](dsge_methods.md)
  and set numerical options in the companion or in Python.
  `read_recursive_mod` only compiles the problem.
- The supported subset has stationary equations with at most one lead and
  lag, no auxiliary variables and no explicit `EXPECTATION` or
  `STEADY_STATE` operators. Every lag used in an identity or expected equation
  must be observed. Use explicit Python callbacks for implicit identities,
  endogenous information structures or non-Gaussian transitions.
- A current observation requires one innovation equation with a single
  distinct shock and only lagged endogenous inputs. Declare the innovation
  variances in the source. Gauss–Hermite integration uses the source covariance
  matrix, including correlations. The default quadrature order is 3, with
  orders from 1 to 100 and up to 10,000 nodes. In a deterministic model omit innovation
  declarations and observe lagged variables only. Parameter overrides follow
  [read_mod](dsge_nonlinear.md).
- Gaussian tails extend beyond any finite rectangle. Check the reported
  quadrature mass leaving the domain and repeat with a wider domain, a
  finer approximation and a different `quadrature_order`. Agreement at a few
  audited points cannot establish a unique or globally accurate solution.
