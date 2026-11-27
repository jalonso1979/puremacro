> 🇬🇧 English · 🇪🇸 [Español](es/var_arrw.md)

# Uniform Sign-and-Zero SVAR Inference (ARRW 2018)

`puremacro.var.identify.arrw` implements exact Bayesian inference for Structural Vector Autoregressions (SVARs) identified with **sign and zero restrictions** following **Arias, Rubio-Ramírez, and Waggoner (2018, *Econometrica*)**.

Traditional rejection-plus-projection heuristics can introduce unintended implicit priors when zero restrictions couple across shocks or when mapping between reduced-form and structural parameterizations. ARRW (2018) resolves this by combining:

1. **Conjugate Normal-Inverse-Wishart (NIW) reduced-form posterior draws** $(B, \Sigma)$ — either closed-form flat/Jeffreys NIW (`prior="flat_niw"`) or conjugate Minnesota NIW (`prior="minnesota"`).
2. **Algorithm 2 (Conditional Uniform Orthogonal Draws)**: drawing columns $q_j$ of $Q \in \mathcal{O}(n)$ sequentially from standard Gaussians projected onto the null space of the zero restrictions and previously drawn columns.
3. **Sign-Restriction Acceptance**: keeping draws whose structural impulse responses $\Psi_h = \Phi_h P Q$ strictly satisfy every sign inequality.
4. **Theorem 3 / Section 4 Importance Weights**: reweighting accepted draws using manifold volume elements $v_{(g \circ f_h)|Z}(A_0, A_+)$ computed via scale-normalized central finite differences, yielding unbiased draws from the Uniform-Normal-Inverse-Wishart (UNIW) posterior conditional on zero and sign restrictions.

---

## Quickstart

```python
import numpy as np
import pandas as pd
from puremacro.var.identify.arrw import sign_zero_arrw

# Simulate a 3-variable recursive SVAR(1)
rng = np.random.default_rng(42)
T, n = 250, 3
A = np.array([[0.5, 0.0, 0.0], [0.1, 0.45, 0.0], [0.0, 0.1, 0.4]])
B0 = np.array([[1.1, 0.0, 0.0], [0.6, 0.9, 0.0], [-0.5, 0.4, 0.8]])
Y = np.zeros((T, n))
for t in range(1, T):
    Y[t] = A @ Y[t - 1] + B0 @ rng.standard_normal(n)
df = pd.DataFrame(Y, columns=["output", "inflation", "rate"])

# Impose impact zeros B0[0, 1] = B0[0, 2] = B0[1, 2] = 0 and sign restrictions
res = sign_zero_arrw(
    df,
    p=1,
    zeros=[(0, 1), (0, 2), (1, 2)],
    signs={(0, 0): 1, (1, 1): 1, (2, 2): 1, (1, 0, 0): 1},
    horizon=12,
    n_draws=200,
    prior="flat_niw",
    weights="importance",
    seed=0,
)

print(res.summary())
print(res.to_frame(target_idx=0, shock_idx=0).head())
```

---

## Methodological Summary

Let $P = \operatorname{chol}(\Sigma)$ ($P P' = \Sigma$) so that $B_0 = P Q$ and structural parameters are $(A_0, A_+) = (P^{-T} Q,\, B P^{-T} Q)$.

- **Identification Rank Condition**: ordering structural shocks $j$ by descending number of zero restrictions $z_{\pi(0)} \ge \dots \ge z_{\pi(n-1)}$, ARRW requires $z_{\pi(k)} \le n - 1 - k$. Overidentifying zero restrictions raise `ValueError`.
- **Importance Weight**: on the zero-restriction manifold $Z \subset \mathbb{R}^{n^2 + k_{\text{reg}} n}$, the Theorem 3 / Section 4 importance weight is:
  $$w(A_0, A_+) \propto \frac{|\det(A_0)|^{-(2n + k_{\text{reg}} + 1)}}{v_{(g \circ f_h)|Z}(A_0, A_+)}$$
  computed in log-space after scalar determinant normalization ($|\det \tilde{A}_0| = 1$) so weights remain exact across arbitrary variable units.
- **No Zero Restrictions**: when `zeros` is empty or `None`, the volume element matches $|\det(A_0)|^{-(2n + k_{\text{reg}} + 1)}$ up to a constant factor $2^n$, so all importance weights are constant and `weight_ess == accepted_count`.
- **Dynamic Zero Restrictions**: `zeros` accepts both impact coordinates `(i, j)` and horizon-specific tuples `(h, i, j)` for $\Psi_h[i, j] = 0$.

---

## Result Object: `ARRWResult`

`ARRWResult` inherits `_IRFPlotMixin` (providing `.plot()`, `.to_frame()`, `.to_markdown()`, `.to_latex()`, `.to_typst()`) and exposes:

| Field / Property | Description |
|---|---|
| `irf_median`, `irf_lower`, `irf_upper` | Weighted median and credibility band arrays of shape `(H+1, n, n)` |
| `irf_quantiles` | Dict mapping quantile levels `{(1-ci)/2, 0.5, 1-(1-ci)/2}` to IRF arrays |
| `accepted_count` / `n_accepted` | Number of accepted structural draws |
| `n_attempts`, `acceptance_rate` | Total candidates evaluated and empirical acceptance ratio |
| `weights` | Normalized importance weights summing to `1.0` |
| `weight_ess` / `ess` | Kish effective sample size $(\sum w_k)^2 / \sum w_k^2$ |
| `weights_status`, `status` | Explicit weighting (`"importance"` / `"unweighted"`) and completion status |
| `accepted_B0`, `accepted_Q`, `accepted_A`, `accepted_Sigma` | Full arrays of accepted structural and reduced-form draws |

---

## Reference

- Arias, J. E., Rubio-Ramírez, J. F., and Waggoner, D. F. (2018). Inference based on structural vector autoregressions identified with sign and zero restrictions: theory and applications. *Econometrica* 86(2), 685–720.
