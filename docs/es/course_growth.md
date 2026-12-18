> 🇬🇧 [English](../course_growth.md) · 🇪🇸 Español

# 1. ¿Qué parte de la producción debe ahorrar el planificador?

[Descargar el cuaderno](tutorials/course_growth.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

En esta primera lección resolverá el mismo problema en papel y en la computadora. Las soluciones difieren ligeramente. Esa diferencia nos dice qué error numérico debemos medir.

## Una decisión por periodo

El planificador recibe capital \(k>0\) y produce \(k^\alpha\). El capital se deprecia por completo. La producción se consume hoy o se instala como capital para mañana. Con utilidad logarítmica,

\[
V(k)=\max_{0<k'<k^\alpha}\{\log(k^\alpha-k')+\beta V(k')\}.
\]

Proponga \(V(k)=A+B\log k\). La derivada respecto al capital siguiente da \(k^\prime/(k^\alpha-k^\prime)=\beta B\). Al igualar el coeficiente del logaritmo del capital se obtiene \(B=\alpha(1+\beta B)\). La sustitución da la regla exacta de ahorro y su punto fijo positivo.

\[
g(k)=\alpha\beta k^\alpha,\qquad k^*=(\alpha\beta)^{1/(1-\alpha)}.
\]

Ejecute las celdas en orden. Localice `k(+1)` en el archivo. Es una decisión. PureMacro añade el valor de continuación al pago actual. Incluirlo de nuevo dentro de `reward` cambiaría el problema.

```python
from importlib.resources import files

import matplotlib.pyplot as plt
import numpy as np
import puremacro as pm

source = files("puremacro.dp").joinpath("_examples/growth.mod")
print(source.read_text())
alpha, beta = .36, .95
print(alpha * beta, (alpha * beta)**(1 / (1 - alpha)))
```

## Resuelva y compruebe el presupuesto

La iteración de valor actualiza repetidamente la función de valor. La iteración de política calcula el valor de una regla fija y después mejora la regla. Ambos métodos solo pueden elegir capital en la malla declarada. En este modelo determinista el segundo eje tiene una sola columna.

```python
model = pm.load(source, params={"nodes": 101})
vfi = model.solve()
pi = model.solve(method="policy_iteration")
k = pi.grids["k"]
kp = pi.policy("k(+1)")[:, 0]
np.testing.assert_allclose(kp + pi.policy("c")[:, 0], k**alpha)
np.testing.assert_allclose(vfi.V, pi.V, atol=3e-8, rtol=0)
print(pi.raw.bellman_residual, np.max(abs(kp - alpha * beta * k**alpha)))
```

El residuo de Bellman se acerca a la precisión de máquina, pero el capital siguiente difiere del óptimo continuo hasta en 0.0120. Una cifra verifica la ecuación discreta de Bellman. La otra evalúa la aproximación del conjunto continuo de decisiones.

## Localice la discrepancia

```python
def compare(discount):
    errors = []
    for n in (51, 101, 201):
        s = pm.load(source, params={"nodes": n, "beta": discount}).solve(method="policy_iteration")
        stock = s.grids["k"]
        gap = s.policy("k(+1)")[:, 0] - alpha * discount * stock**alpha
        errors.append(abs(gap).max())
        print(n, round(errors[-1], 6), s.raw.bellman_residual)
    return np.array(errors)

errors = compare(beta)
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.5), layout="constrained")
ax[0].plot(k, alpha * beta * k**alpha, color="#b54a21", label="Exacta")
ax[0].plot(k, kp, ".", color="#006c72", label="Malla")
ax[0].set(xlabel="Capital actual", ylabel="Capital siguiente")
ax[0].legend(frameon=False)
ax[1].plot([51, 101, 201], errors, "o-", color="#006c72")
ax[1].set(xticks=[51, 101, 201], xlabel="Nodos", ylabel="Error máximo de ahorro")
plt.show()
```

**Ejercicio**. Un planificador menos paciente tiene un factor de descuento de 0.90. Prediga la nueva tasa de ahorro y la dirección del cambio en el estado estacionario. ¿Basta ampliar el dominio manteniendo una malla gruesa?

```python
new_beta = .90
new_errors = compare(new_beta)
print(alpha * new_beta, (alpha * new_beta)**(1 / (1 - alpha)))
assert new_errors[-1] < .005 and errors[-1] < .007
```

**Solución**. La tasa de ahorro baja de 34.2% a 32.4%. El capital estacionario cae de 0.1870 a 0.1719. Con 201 nodos el nuevo error máximo es 0.00474. Ampliar el dominio manteniendo el número de nodos puede aumentar las distancias entre decisiones. Compruebe por separado las cotas y el espaciado.

A continuación, [introduzca productividad estocástica](course_stochastic.md). ¿Se conserva la tasa de ahorro?
