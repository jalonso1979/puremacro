> 🇬🇧 [English](../dp_two_asset_economy.md) · 🇪🇸 Español

# ¿Quién tiene riqueza sin ahorros líquidos?

[Descargar el cuaderno](tutorials/dp_two_asset_economy.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

Ejecute `python -m pip install -e .` desde la raíz de esta versión de desarrollo en el entorno del cuaderno.

El gobierno aumenta la oferta de bonos de corto plazo. ¿Sube su rendimiento de equilibrio? ¿Carecen de riqueza todos los hogares sin saldos líquidos? Vamos a determinar dos precios, obtener la distribución estacionaria y comparar las respuestas al cambiar la malla.

Las cifras son supuestos o resultados de una economía teórica de dotaciones. PureMacro integra sobre una cadena de Markov y distribuye la masa de probabilidad según las reglas de decisión. El ejercicio prescinde de muestras de hogares, historias simuladas y observaciones empíricas.

## Leer el modelo

```python
from importlib.resources import files
from pathlib import Path

import numpy as np
import puremacro as pm

source = Path(str(files("puremacro.dp").joinpath("_examples/two_asset_economy.mod")))
print(source.read_text(encoding="utf-8"))
model = pm.load(source)
print(model.spec.explain())
print(model.diagnose(strict=True))
```

El bloque `two_asset_economy` recibe seis campos escalares. `output` es la dotación agregada \(Y\), `bonds` es el saldo \(B\) de bonos reales a un periodo medidos a la par, `consols` es la cantidad \(U\) de bonos perpetuos y `coupon` es el pago real constante \(\kappa\) de cada bono perpetuo. Los dos campos restantes, `bond_guess` y `price_guess`, inician la búsqueda de la tasa neta \(r_b\) y del precio \(q\) del bono perpetuo. Cambiar los valores iniciales mantiene fija la oferta.

El estado líquido \(b\) se mide a la par. El estado ilíquido \(a\) es el **valor de mercado** de la tenencia de bonos perpetuos. A precio estacionario, el rendimiento es \(r_a=\kappa/q\). Un hogar que reinvierte todo el cupón elige \(a'=(1+r_a)a\) y evita el costo de ajuste. Las demás decisiones incurren en el costo convexo `chi` que el archivo define en función de \(d=a'-(1+r_a)a\). El ajuste consume bienes.

El hogar elige saldos no negativos para maximizar la utilidad descontada con aversión relativa al riesgo constante. La restricción presupuestaria y la regla de financiamiento público son

\[
c+a'+b'+\chi=(1+r_b)b+(1+r_a)a+wz,\qquad
w=\frac{Y-r_b B-\kappa U}{E[z]}.
\]

La variable \(z\) determina la dotación relativa de cada hogar. Un impuesto proporcional a las dotaciones financia los intereses y cupones. El factor `w` determina el ingreso disponible por unidad de \(z\). Este ejemplo deja fuera la oferta de trabajo y la producción.

## Comprobar ambos mercados

Para cada par de precios, el programa resuelve el problema del hogar por el método de la malla endógena con dos activos y calcula la masa invariante con una matriz de transición dispersa. La búsqueda de precios exige \(E[b]-B=0\) y \(E[a]-qU=0\). Multiplicar \(U\) por \(q\) expresa la oferta en las mismas unidades que el estado del hogar. Las dos últimas columnas de `history` muestran los excesos de demanda con su signo en esas unidades.

```python
base = model.solve()
print(base.history.to_string(index=False))
print(base.levels)
print(base.validate(required=["market", "accounting", "stationarity", "budget", "euler"],
                    strict=True))

s = base.levels
np.testing.assert_allclose([base.household.mean("b(+1)"), base.household.mean("a(+1)")],
                           [model.spec.bonds, s.q * model.spec.consols], atol=1e-8, rtol=0)
np.testing.assert_allclose(s.Y, s.C + s.CHI, atol=1e-8, rtol=0)
```

El caso base da \(r_b\approx0.024867\) y \(q\approx0.999167\). Compare también `base.household.mean("a")` con `s.q * model.spec.consols`. En el estado estacionario, tanto las tenencias de hoy como las decisiones para mañana deben igualar las ofertas. Para verificar el mercado de bienes se suman el consumo y los costos de ajuste. El servicio de la deuda ya entra en el ingreso y los rendimientos.

## Medir la liquidez por grupos de riqueza

```python
p = base.profile(groups=5)
print(p.round(5).to_string())
rates = ["zero_liquid", "illiquid_only", "binding_next"]
print(100 * (p.mass @ p[rates]))
np.testing.assert_allclose(p.zero_liquid @ p.mass, base.distribution[:, 0, :].sum())
np.testing.assert_allclose(p.illiquid_only @ p.mass, base.distribution[1:, 0, :].sum())
```

`profile` ordena la riqueza inicial \(a+b\) de menor a mayor y divide la población en grupos de igual masa. Si hay empates, cada grupo toma la misma fracción de la masa de cada estado empatado. Las diferencias debidas al redondeo de las sumas se tratan como empates y la riqueza cero se mantiene separada. Más de un quintil carece de riqueza. Las columnas `liquid_share`, `illiquid_share` y `consumption_share` tienen como denominadores los totales de la economía. Cada columna suma uno. Las tres tasas usan la población **de cada grupo**.

| Columna | Evento | Población en el caso base |
| --- | --- | ---: |
| `zero_liquid` | \(b=0\) | 42.58% |
| `illiquid_only` | \(b=0,\ a>0\) | 5.76% |
| `binding_next` | \(b'\leq10^{-12}\) | 41.75% |

Reste la segunda tasa de la primera para obtener la masa sin activos. La última tasa mide una decisión. En una malla finita, una decisión de ahorro positiva por debajo del primer nodo positivo puede asignar cierta probabilidad al cero en el periodo siguiente por interpolación. Por ello la masa estacionaria en cero puede superar la fracción que elige ahorrar cero.

## Detectar un resultado engañoso

```python
coarse = pm.load(source, params={"nodes": 12}).solve(strict=False)
check = coarse.validate()
print(check)
assert not check.passed
```

La malla gruesa iguala ofertas y demandas con un error inferior a \(10^{-8}\), aunque la mayor violación de las condiciones de optimalidad de la cartera ronda 0.0216 en unidades de consumo presente. PureMacro verifica las condiciones de Kuhn–Tucker en cada nodo y en el centro de cada celda para cada nivel de ingreso. Si el límite inferior es vinculante se permite una desigualdad en la dirección correspondiente. La tolerancia predeterminada es 0.01. Con 36 nodos por activo el error máximo ronda 0.0084. La prueba cubre un conjunto finito de puntos.

La prueba `valuation` verifica la ecuación de valor bajo la política calculada. La prueba `envelope` compara los valores marginales de ambos activos con las condiciones de la envolvente. La curvatura de la utilidad debe ser independiente de los precios y del ingreso disponible.

La llamada habitual `solve()` rechaza el resultado si falla alguna prueba. Con `strict=False` se puede examinar una violación de Euler o una decisión que alcance un límite superior numérico. El cálculo se detiene si la masa en cualquier borde superior supera \(10^{-6}\), la iteración falla, los presupuestos se incumplen, la masa no es estacionaria o los mercados no se equilibran.

## Aumentar la deuda líquida y afinar la malla

```python
def solve_at(nodes, debt):
    return pm.load(source, params={"nodes": nodes, "B": debt}).steady_state()

for nodes in (36, 56):
    low = base if nodes == 36 else solve_at(nodes, 0.09)
    high = solve_at(nodes, 0.10)
    print(nodes, "Δr_b (bp)", 10000 * (high.levels.r_b - low.levels.r_b))
    for x in (low, high):
        print(x.levels[["B", "q", "r_b", "Tax"]].round(6).to_dict(),
              (100 * x.profile(1)[rates].iloc[0]).round(3).to_dict())
```

Al pasar \(B\) de 0.09 a 0.10 la tasa líquida sube unos 9.6 puntos base en ambas mallas. El precio del bono perpetuo baja de 0.9992 a 0.9819 aproximadamente con 36 nodos. El gobierno recauda más. Cae la fracción sin ahorro líquido en ambas mallas, aunque su magnitud es sensible a la resolución. Como ejercicio, amplíe la malla líquida cambiando el factor 0.9 del texto que se imprimió al principio y pase el texto modificado a `pm.load`. Compare por separado los precios y las participaciones de cada grupo.

## ¿Qué se puede modificar en el archivo?

- Conserve el presupuesto de dos activos, el costo y el objetivo CRRA que requiere el método de la malla endógena. Declare primero el activo ilíquido y luego el líquido, cada uno sobre una malla creciente desde cero con al menos tres nodos. Use un solo proceso de Markov finito e irreducible con ingresos positivos. La implementación admite hasta 50,000 estados conjuntos. El producto del número de estados conjuntos por el número de niveles de ingreso no puede superar 1,000,000.
- `params` permite cambiar parámetros declarados antes de evaluar las mallas y las expresiones de oferta. `w`, `r_a` y `r_b` son endógenos. Las ofertas, la dotación, el cupón y el precio inicial deben ser positivos. Comience con ingreso disponible positivo, \(-1<r_b<r_a\) y \(0<r_a<1/\beta-1\).
- `solve(method=egm)` acepta `tol` y `max_iter` para la iteración del hogar, `xtol` para el máximo exceso de demanda en valor absoluto y `max_evals` para el número de veces que se resuelve el problema del hogar. Aun con una tolerancia absoluta holgada, el error de cada mercado no puede exceder una millonésima de la oferta correspondiente, ni el error de bienes una millonésima de la dotación. `validate` vuelve a calcular los residuos.
- El ejercicio compara asignaciones estacionarias para dos ofertas. No determina la transición de equilibrio, choques agregados, una regla monetaria ni la unicidad global. Las declaraciones son una extensión de PureMacro a la sintaxis de estilo Dynare.

Continúe con las [transiciones HANK con dos activos](two_asset_transition.md) para añadir ajuste de precios y una regla monetaria al mismo hogar.
