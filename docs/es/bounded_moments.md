> 🇬🇧 [English](../bounded_moments.md) · 🇪🇸 Español

# ¿Qué decisiones se mantienen ante el error numérico?

Dos modelos pueden reproducir las mismas varianzas y discrepar sobre el choque
dominante. Truncar la solución puede incluso cambiar la decisión de una prueba.
Estas funciones amplían la [prueba de hipótesis puntual](identification_robust_inference.md)
con una cota del error numérico y un dominio de búsqueda finito.

## ¿Podemos dejar de refinar el modelo?

Para un AR(1) con innovaciones de varianza unitaria, la varianza y la covarianza
de primer orden son $(1, \rho)/(1-\rho^2)$. Al sumar los primeros $H$ productos
de respuestas al impulso queda fuera exactamente $\rho^{2H}$ veces este vector.
Construimos dos vectores de momentos con estadísticos exactos de 4 y 9. El
valor crítico al 5% con dos momentos es 5.991. La covarianza es un supuesto
del ejemplo.

```python
import numpy as np
from puremacro.structural import (
    MomentTargets, bound_moment_test, invert_bounded_moments, moment_restriction_test,
)

rho = .98
cov = np.array([[.25, .12], [.12, .36]])
direction = np.array([1., rho])
scale = np.linalg.norm(np.linalg.solve(np.linalg.cholesky(cov), direction))
full = direction / (1 - rho**2)

def at_horizon(h, distance):
    target = MomentTargets(full + distance * direction / scale, cov, ("variance", "lag1"))
    psi = rho**np.arange(h + 1)
    approx = [psi[:-1] @ psi[:-1], psi[:-1] @ psi[1:]]
    test = moment_restriction_test(target, approx, calibration="gaussian_known")
    tail = scale * rho**(2*h) / (1 - rho**2)
    return bound_moment_test(test, tail, source="AR(1) geometric tail", kind="bound")

for distance in (2., -3.):
    for h in (96, 160):
        print(at_horizon(h, distance).to_frame())
assert at_horizon(96, 2.).accepted is None
assert at_horizon(160, 2.).accepted is True
assert at_horizon(160, -3.).accepted is False
```

| Estadístico exacto | Términos | Estadístico calculado | Rango bajo la cota | Decisión |
|---:|---:|---:|---:|---|
| 4 | 96 | 9.903 | [4.000, 18.437] | Sin resolver |
| 4 | 160 | 4.353 | [4.000, 4.721] | No rechazar |
| 9 | 96 | 3.434 | [0.499, 9.000] | Sin resolver |
| 9 | 160 | 8.489 | [7.993, 9.000] | Rechazar |

Sea $V$ la **covarianza total fija del error de los momentos estimados** y
$W$ una matriz con $W^T W=V^{-1}$. El usuario aporta una cota $r$ para la norma
del error determinista transformado por $W$. Dado el estadístico calculado
$S$, la desigualdad triangular da el rango exacto para esa bola de errores

$$
[\max(0,\sqrt S-r)^2,\ (\sqrt S+r)^2].
$$

El resultado conserva la prueba original en `test`, su estadístico y valor p,
el rango de estadísticos y las cotas del valor p. `accepted` vale True cuando
todo el rango queda en el valor crítico o por debajo, False cuando lo supera
por completo y None en los demás casos. Consulta `status` si falla la prueba
inicial. Un radio cero reproduce la decisión original.

Usa `kind="bound"` si puedes justificar la cota de forma independiente. La opción
predeterminada `kind="sensitivity"` permite estudiar un radio hipotético. Registra
los supuestos en `source`. La diferencia entre dos mallas por sí sola no demuestra
una cota superior. En simulaciones incorpora primero la [incertidumbre muestral y de Monte Carlo](simulation_aware_smm.md)
a la covarianza. La bola numérica mantiene fija esa matriz. El procedimiento
no corrige errores en la estimación de la covarianza.

## ¿Qué ocurre entre los puntos de la malla?

Los valores −2, 0 y 2 se rechazan, pero hay dos regiones admisibles. El
momento del modelo es $x^2$ y el error estándar es 0.1. El valor absoluto de
la derivada en unidades estandarizadas es $20|x|$. De ahí sale una cota
local de Lipschitz para la tasa de variación en cada intervalo.

```python
targets = MomentTargets([1.], [[.01]], ("square",))
result = invert_bounded_moments(
    targets, lambda x: [x**2], (-2., 2.),
    lipschitz=lambda a, b: 20 * max(abs(a), abs(b)),
    radius=0., source="|2x| / 0.1", kind="bound", xtol=1e-6,
)
print(result.inner, result.outer, result.unresolved)
assert len(result.outer) == 2
assert result.contains(-1.) is True and result.contains(1.) is True
assert result.contains(0.) is False
assert not result.budget_exhausted
print(result.to_frame().groupby("reason").size())
```

En $[a,b]$ se evalúa el modelo en el punto medio $m$. Se aplica la fórmula
puntual con radio $r(m)+L(a,b)\max(m-a,b-m)$ y se dividen los intervalos
ambiguos por niveles. `lipschitz` admite una constante o una función de los
extremos. Acota la variación de los **momentos verdaderos del modelo tras
la transformación por W**. `radius` admite una constante o una función del
punto de evaluación y acota la distancia entre los momentos calculados y los
verdaderos en ese punto. `kind` y `source` describen ambos supuestos. Usa una
covarianza fija definida positiva en `targets` y conserva el orden de los momentos.

- `inner` contiene solo valores admisibles bajo todos los errores permitidos.
  `outer` incluye todos los valores que podrían ser admisibles y las celdas
  pendientes. Usa el **conjunto exterior** para descartar candidatos. Cada
  componente puede contener varias regiones. El análisis se limita a `domain`.
- `contains(x)` devuelve True dentro del conjunto interior, False fuera del
  exterior y None en el resto del dominio. Las celdas cerradas contiguas
  comparten extremos. `unresolved` agrupa celdas ambiguas adyacentes. Un
  contacto con el borde o una tangencia aislada pueden quedar sin resolver.
- `xtol` limita la anchura de cada celda ambigua. Un radio grande puede dejar
  muchas celdas contiguas sin resolver. `max_evaluations` cuenta las llamadas al
  modelo. Cada división requiere dos llamadas. Consulta `budget_exhausted`,
  `summary()` y los intervalos finales con los motivos de parada en `to_frame()`.
- Los momentos no finitos y los fallos numéricos dejan la celda afectada en el
  conjunto exterior. Las excepciones de las funciones del usuario se propagan.
  El radio se redondea hacia fuera. El usuario debe comprobar los valores
  del modelo, la transformación y los supuestos de variación. Si el número
  de condición estimado en norma infinito de la matriz de correlaciones
  alcanza $1/\sqrt{\epsilon}$, unos 67 millones en float64, la covarianza
  queda sin resolver. La función no regulariza la matriz.
- Sin una cota de variación justificada, usa `evaluate_moment_grid` para
  presentar resultados puntuales. Si el índice es cuadrático y escalar,
  `invert_quadratic_moments` puede recuperar componentes exactos y puntos aislados.

## ¿Bastan dos varianzas para identificar el origen del ciclo?

En el [ejemplo DSGE trimestral](dsge_band_variance.md), la oferta sigue
un AR(1) y la demanda es ruido blanco. La desviación estándar de la innovación
de oferta es la mitad de la de demanda. Normalizamos a uno la varianza total
del producto. Dos persistencias en [0, 0.97] dan una varianza cíclica de 0.30.

| Persistencia | Peso de la oferta en ciclos de 6–32 trimestres | Covarianza de primer orden |
|---:|---:|---:|
| 0.29839 | 29.16% | 0.06425 |
| 0.86163 | 54.19% | 0.42437 |

Con errores estándar supuestos de 0.01 y 0.001 y correlación de 0.25, el
conjunto exterior con dos momentos implica dos rangos para el peso de la
oferta, aproximadamente **28.39–29.94%** y **53.26–55.11%**. Al añadir la
covarianza de primer orden de cada calibración se descarta la otra rama.
El valor crítico aumenta con tres momentos, por lo que el intervalo que
queda puede ser más amplio.

Ejecuta estos comandos desde el repositorio. El ejemplo deduce las cotas
de la derivada a partir del espectro y verifica ambas soluciones con el
modelo DSGE. El segundo comando genera 500 vectores gaussianos de momentos
por calibración con covarianza conocida. Contrasta las decisiones de los
intervalos con pruebas directas de ambos candidatos. La precisión es artificial.

```sh
python -m tools.reference_validation.frequency_identification
python -m tools.reference_validation.validate_bounded_inversion
python -m tools.reference_validation.validate_bounded_inversion --details > trials.csv
```
