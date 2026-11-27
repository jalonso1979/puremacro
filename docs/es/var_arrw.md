> 🇬🇧 [English](../var_arrw.md) · 🇪🇸 Español

# Inferencia SVAR uniforme con restricciones de signo y cero (ARRW 2018)

`puremacro.var.identify.arrw` implementa la inferencia bayesiana exacta para modelos de Vectores Autorregresivos Estructurales (SVAR) identificados mediante **restricciones de signo y cero**, siguiendo a **Arias, Rubio-Ramírez y Waggoner (2018, *Econometrica*)**.

Los procedimientos heurísticos de rechazo y proyección pueden introducir distribuciones a priori implícitas no deseadas cuando las restricciones de cero acoplan distintas perturbaciones o al transformar parámetros entre la forma reducida y la forma estructural. ARRW (2018) resuelve este problema combinando:

1. **Extracciones conjugadas Normal-Inversa-Wishart (NIW) de la forma reducida** $(B, \Sigma)$ — ya sea mediante el caso analítico plano/Jeffreys (`prior="flat_niw"`) o mediante la priori conjugada de Minnesota (`prior="minnesota"`).
2. **Algoritmo 2 (Extracciones ortogonales uniformes condicionales)**: muestreo secuencial de cada columna $q_j$ de $Q \in \mathcal{O}(n)$ proyectando vectores gaussianos estándar sobre el espacio nulo de las restricciones de cero y las columnas previas.
3. **Aceptación por restricciones de signo**: conservación de las extracciones cuyas respuestas al impulso $\Psi_h = \Phi_h P Q$ satisfacen estrictamente las desigualdades de signo.
4. **Ponderadores de importancia (Teorema 3 / Sección 4)**: reponderación mediante elementos de volumen en variedades $v_{(g \circ f_h)|Z}(A_0, A_+)$ calculados con diferencias finitas centradas normalizadas por escala, generando extracciones insesgadas de la distribución a posteriori Uniforme-Normal-Inversa-Wishart (UNIW) condicionada a las restricciones de cero y signo.

---

## Inicio rápido

```python
import numpy as np
import pandas as pd
from puremacro.var.identify.arrw import sign_zero_arrw

# Simular un SVAR(1) recursivo de 3 variables
rng = np.random.default_rng(42)
T, n = 250, 3
A = np.array([[0.5, 0.0, 0.0], [0.1, 0.45, 0.0], [0.0, 0.1, 0.4]])
B0 = np.array([[1.1, 0.0, 0.0], [0.6, 0.9, 0.0], [-0.5, 0.4, 0.8]])
Y = np.zeros((T, n))
for t in range(1, T):
    Y[t] = A @ Y[t - 1] + B0 @ rng.standard_normal(n)
df = pd.DataFrame(Y, columns=["output", "inflation", "rate"])

# Imponer ceros de impacto B0[0, 1] = B0[0, 2] = B0[1, 2] = 0 y signos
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

## Resumen metodológico

Sea $P = \operatorname{chol}(\Sigma)$ ($P P' = \Sigma$) de manera que $B_0 = P Q$ y los parámetros estructurales sean $(A_0, A_+) = (P^{-T} Q,\, B P^{-T} Q)$.

- **Condición de rango de identificación**: al ordenar las perturbaciones estructurales en orden decreciente de restricciones de cero $z_{\pi(0)} \ge \dots \ge z_{\pi(n-1)}$, ARRW exige $z_{\pi(k)} \le n - 1 - k$. Restricciones sobreidentificadas lanzan `ValueError`.
- **Ponderador de importancia**: sobre la variedad definida por las restricciones de cero $Z \subset \mathbb{R}^{n^2 + k_{\text{reg}} n}$, el ponderador del Teorema 3 / Sección 4 es:
  $$w(A_0, A_+) \propto \frac{|\det(A_0)|^{-(2n + k_{\text{reg}} + 1)}}{v_{(g \circ f_h)|Z}(A_0, A_+)}$$
  evaluado en escala logarítmica tras normalizar el determinante ($|\det \tilde{A}_0| = 1$) para garantizar invariancia exacta ante cambios de unidades.
- **Sin restricciones de cero**: cuando `zeros` está vacío o es `None`, el elemento de volumen coincide con $|\det(A_0)|^{-(2n + k_{\text{reg}} + 1)}$ salvo el factor constante $2^n$, por lo que los ponderadores son constantes y `weight_ess == accepted_count`.
- **Restricciones dinámicas**: `zeros` admite tanto pares de impacto `(i, j)` como tuplas `(h, i, j)` para imponer $\Psi_h[i, j] = 0$.

---

## Objeto de resultado: `ARRWResult`

`ARRWResult` hereda `_IRFPlotMixin` (proporcionando `.plot()`, `.to_frame()`, `.to_markdown()`, `.to_latex()` y `.to_typst()`) y expone:

| Campo / Propiedad | Descripción |
|---|---|
| `irf_median`, `irf_lower`, `irf_upper` | Mediana ponderada y bandas de credibilidad de forma `(H+1, n, n)` |
| `irf_quantiles` | Diccionario que mapea cuantiles `{(1-ci)/2, 0.5, 1-(1-ci)/2}` a matrices IRF |
| `accepted_count` / `n_accepted` | Número de extracciones estructurales aceptadas |
| `n_attempts`, `acceptance_rate` | Total de candidatos evaluados y tasa empírica de aceptación |
| `weights` | Ponderadores de importancia normalizados (suman `1.0`) |
| `weight_ess` / `ess` | Tamaño muestral efectivo de Kish $(\sum w_k)^2 / \sum w_k^2$ |
| `weights_status`, `status` | Estado explícito de ponderación (`"importance"` / `"unweighted"`) y estado de muestreo |
| `accepted_B0`, `accepted_Q`, `accepted_A`, `accepted_Sigma` | Arreglos completos de extracciones aceptadas |

---

## Referencia

- Arias, J. E., Rubio-Ramírez, J. F., y Waggoner, D. F. (2018). Inference based on structural vector autoregressions identified with sign and zero restrictions: theory and applications. *Econometrica* 86(2), 685–720.
