> 🇬🇧 [English](../hank_adjoint.md) · 🇪🇸 Español

# ¿Cómo afecta un cambio en la tasa de política al consumo medio?

Elija fechas y ponderaciones para el consumo agregado en el
[equilibrio HANK de un activo](hank_equilibrium.md). Al resolver una vez
el sistema adjunto se obtiene la sensibilidad de esa suma ponderada al
intercepto de la regla de Taylor en **cada fecha del choque**. Un producto
escalar permite evaluar otras trayectorias con la misma linealización.

## Consumo medio en los primeros cuatro periodos

```python
import numpy as np
from puremacro.models import calibrate_one_asset_hank, hank_consumption_gradient

steady = calibrate_one_asset_hank(n_a=100, n_e=3)
weights = np.r_[np.full(4, 0.25), np.zeros(36)]
result = hank_consumption_gradient(steady, weights)
shock = -0.0025 * 0.61 ** np.arange(result.horizon)
response = result.gradient @ shock
assert response > 0 and result.gradient[-1] == 0
np.testing.assert_allclose(result.gradient, result.direct + result.equilibrium)
print(response, result.summary())
print(result.to_frame().head())
```

El ejemplo reduce inicialmente el intercepto en 25 puntos básicos y
multiplica el recorte por 0.61 en cada periodo posterior. El consumo medio
en los primeros cuatro periodos aumenta aproximadamente **0.0010022** en
niveles, un **0.10022%** del consumo estacionario normalizado. La derivada
ante un aumento aislado en la fecha 0 es de alrededor de −0.13323 por unidad
de la tasa expresada en decimales. Multiplíquela por 0.0001 para un aumento
de un punto básico. La última derivada vale exactamente cero porque el
último intercepto afecta por primera vez al rendimiento realizado fuera del
horizonte. Los choques anteriores sí pueden afectar al consumo final.

La longitud de `weights` fija el horizonte $T\ge 2$. Se admiten ponderaciones
de ambos signos, sin descuento ni normalización automática. Para medir el
cambio en la respuesta del consumo entre las fechas 0 y 3, asigne −1 y +1 a
esas fechas y cero a las demás. En `to_frame()`, `weight` corresponde a
la fecha de consumo y `gradient` a la del choque.

## El sistema transpuesto

Agrupamos las desviaciones de inflación, salario real y producto en $x$.
Sean $s$ la trayectoria del choque monetario, $w$ las ponderaciones y
$\Delta C$ la respuesta del consumo agregado. Los jacobianos densos de
secuencias del modelo dan

$$
A x+B s=0,\qquad \Delta C=C x+D s.
$$

Al resolver $A^\top\lambda=C^\top w$ se obtiene el gradiente de
$w^\top\Delta C$,

$$
g=D^\top w-B^\top\lambda.
$$

`direct` mantiene fijo $x$ e incluye la respuesta de los impuestos al
rendimiento real. `equilibrium` recoge el efecto de las tres incógnitas
agregadas. El vector adjunto agrupa los multiplicadores de la curva de
Phillips y de las condiciones de equilibrio de activos y trabajo, en ese
orden. Cada llamada verifica el estado estacionario, vuelve a calcular los
jacobianos de los hogares sobre una copia y factoriza una vez el sistema
denso de dimensión $3T$. La factorización LU requiere tiempo $O(T^3)$ y
memoria $O(T^2)$. El sistema transpuesto tiene un solo término independiente
vectorial para todas las fechas del choque.

`residual_norm` mide $\|A^\top\lambda-C^\top w\|_\infty$.
`backward_error` divide el residuo por
$\|A\|_1\|\lambda\|_\infty+\|C^\top w\|_\infty$ y vale cero si todas las
ponderaciones son cero. Se rechazan errores superiores a $10^{-10}$,
resultados no finitos y sistemas cuyo inverso estimado del número de
condición en norma 1 (`reciprocal_condition`) sea menor o igual a $3T$
veces el épsilon de máquina.

## Interpretación y comprobaciones

El estado estacionario debe pasar las comprobaciones del modelo de un
activo. Tanto el residuo máximo de mercado como la masa en el último nodo
de activos deben ser como máximo $10^{-8}$. El error relativo máximo de
Euler, ajustado por la restricción de endeudamiento, no puede superar
0.01. Una malla gruesa puede incumplir estos criterios aun cuando
converja la calibración.

La calibración, la distribución inicial de activos y habilidades y el
valor marginal terminal permanecen fijos. Las distribuciones posteriores
responden a la política. La medida se limita al consumo y excluye el
bienestar y los efectos de recalibración. Las derivadas de los hogares
emplean diferencias centradas con paso $10^{-5}$ al resolver hacia atrás
e intervalos fijos de interpolación en las loterías de activos. El límite
de endeudamiento y los cruces de nodos pueden cambiar las pendientes.
Un residuo lineal pequeño dice poco sobre esos errores. Varíe la malla, el
horizonte y la magnitud del choque antes de evaluar políticas.

Ejecute `python -m tools.reference_validation.validate_hank_adjoint` desde la
raíz del repositorio. En una prueba local con la malla de 100 por 3, el
error máximo del gradiente a 40 periodos frente a todas las columnas
directas del mismo sistema fue inferior a $6\times10^{-16}$. La respuesta
escalar del ejemplo difirió de la trayectoria lineal archivada de los
autores en menos de $5.4\times10^{-14}$. En una cadena determinista de 10
periodos, el solucionador no lineal comprobó cuatro direcciones y tres
tamaños de paso. El mayor error direccional absoluto fue inferior a
$2.72\times10^{-7}$. Esta última prueba comparte las ecuaciones de los
hogares y resuelve el equilibrio de forma independiente.
