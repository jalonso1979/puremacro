> 🇬🇧 [English](../dp_robustness.md) · 🇪🇸 Español

# ¿Podemos saber quién gana con la reforma?

[Descargar el cuaderno](tutorials/dp_robustness.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

Este ejemplo requiere la versión de desarrollo con `Economy.robustness`. Ejecute `python -m pip install -e . matplotlib` desde la raíz del repositorio en el entorno del cuaderno. La versión publicada 7.1.0 permite resolver [la economía de referencia](dp_economy.md).

Elevamos el impuesto a la nómina de 5% a 10% y repartimos lo recaudado en partes iguales. En el modelo incluido, las dos primeras tasas son 5% y aproximadamente 7.14%. A partir de la fecha 2 la tasa se mantiene en 10%. ¿Puede el gobierno afirmar que, en promedio, los hogares de **cada** grupo de productividad inicial ganan con la reforma?

## Distinga tres preguntas

1. ¿Aumenta el bienestar antes de conocer la riqueza y la productividad iniciales? `welfare` mide el cambio porcentual permanente en el consumo del escenario base que iguala la utilidad esperada de la reforma.
2. ¿Cuántas personas ganan? `winners`, `losers` y `unresolved` son porcentajes de la población inicial. Si el valor absoluto del equivalente en consumo de un hogar es menor o igual a 0.0001%, dejamos su clasificación pendiente.
3. ¿Qué grupos iniciales ganan en promedio? Para el estado de productividad \(j\), el estudio calcula
   \[
   g_j=\frac{\sum_{i,a}\mu_0(i,a,j)\,\mathrm{CEV}(i,a,j)}
                   {\sum_{i,a}\mu_0(i,a,j)} .
   \]
   \(i\) identifica los tipos permanentes de hogar cuando los hay. El promedio condicional de equivalentes individuales suele diferir del equivalente que se obtiene de la utilidad esperada del grupo. Aquí `group_2` corresponde a la mayor eficiencia inicial. Para otros modelos consulte `study.metadata["efficiency"]`.

```python
from importlib.resources import files
from pathlib import Path

import puremacro as pm

source = Path(str(files("puremacro.dp").joinpath("_examples/redistribution.mod")))
model = pm.load(source, params={"reform_tax": 0.10})
study = model.robustness(
    grids=[240, 480], horizons=[160, 220], tolerances=[1e-8],
    outcomes=["welfare", "winners", "group_welfare"],
    threshold_percent=0.0001, stability_pp=0.01,
)
print(study.summary())
print(study.runs[["nodes", "periods", "status", "group_2", "market_error", "euler_max"]])
assert study.runs.status.eq("ok").all()
assert study.assessment.loc["welfare", "verdict"] == "stable"
assert study.assessment.loc["group_2", "direction"] == "sign change"
```

Cada combinación parte de su propio equilibrio estacionario. El número de nodos cambia únicamente en el constructor de la malla. Se conservan la curvatura y los extremos. Las demás ecuaciones, los parámetros y el calendario fiscal permanecen fijos. La tolerancia controla el equilibrio de los mercados. Se mantienen las tolerancias del método de malla endógena, de la ecuación de Euler y de la condición terminal. Exigir mayor precisión al equilibrar los mercados puede dejar casi intacto el error de aproximación.

## Mantenga lo demás constante

```python
import matplotlib.pyplot as plt

print(study.sensitivity())
for axis in ("nodes", "periods"):
    changes = study.contrasts(axis)
    print(axis, changes[["before", "after", "ok", "welfare", "group_2"]])

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
for ax, outcome in zip(axes, ("welfare", "group_2")):
    study.plot(outcome, ax=ax)
    ax.ticklabel_format(style="plain", axis="y", useOffset=False)
plt.show()
```

`study.sensitivity()` muestra el mayor cambio absoluto de cada eje y cuenta los pares resueltos. Cada diferencia de `contrasts` es el segundo valor menos el primero, en puntos porcentuales. El número de nodos, el horizonte y la cota superior aumentan. Las tolerancias se vuelven más estrictas. Si falla una solución, quedan pendientes las comparaciones a ambos lados. Consulte `study.runs.error` para identificar la causa. Por ejemplo, `model.robustness(horizons=[4, 160])` muestra la discrepancia terminal a cuatro periodos. Un horizonte más largo permite que la distribución se acerque al nuevo equilibrio estacionario.

Para reproducir el experimento completo, use `grids=[240, 480, 960, 1920]` y `tolerances=[1e-8, 1e-10]` en la primera celda. Con 220 periodos y tolerancia \(10^{-8}\) se obtienen los siguientes valores redondeados.

| Nodos de activos | CEV ex ante (%) | CEV medio del grupo 2 (%) | Ganadores (%) |
|---:|---:|---:|---:|
| 240 | 0.351869 | +0.001216 | 84.738 |
| 480 | 0.350701 | −0.000254 | 84.663 |
| 960 | 0.350720 | +0.000020 | 84.627 |
| 1,920 | 0.350659 | −0.000012 | 84.682 |

La ganancia agregada se mantiene cerca de 0.35% en las 16 soluciones. En las dos mallas más finas, el promedio del grupo de mayor eficiencia queda dentro de la banda de indiferencia y cambia de signo. La evidencia resulta insuficiente para afirmar que todos los grupos ganan. El orden de los tres promedios se conserva en las 16 soluciones. Podemos conocer el orden y seguir teniendo dudas sobre el signo.

## Decida cuánta precisión necesita

- `threshold_percent` fija la banda de indiferencia individual. También permite detectar promedios cercanos a cero y diferencias pequeñas entre grupos. `stability_pp` fija el rango máximo aceptable entre soluciones, en puntos porcentuales. Elija ambos valores en función de la pregunta económica. Estos criterios descriptivos no demuestran la convergencia.
- Una sola solución recibe la etiqueta `untested`. Un fallo deja el estudio `incomplete`. Una masa excesiva en el nodo superior genera la alerta `boundary`. Con tipos permanentes se usa la mayor probabilidad condicional entre tipos. Pruebe `upper_bounds=[180, 240]` para reescalar la distancia respecto al límite de endeudamiento. Aumente también los nodos para comprobar el efecto del espaciado.
- `study.rankings` compara pares de la misma familia. Agregue `"type_welfare"` a `outcomes` para [un modelo con distintos factores de descuento](dp_household_types.md). Cada cifra representa el equivalente en consumo ex ante dentro del tipo correspondiente. Una inversión del orden requiere observar ambas ordenaciones fuera de la banda.
- El método admite economías de un activo con mercados interdependientes y una transición declarada. Para variar los nodos se requiere una única llamada de tres argumentos a `linspace`, `geomspace` o `logspace` en la expresión de activos. Si una medida transitoria escalar dura hasta la fecha terminal, variar el horizonte alteraría su duración. Especifique la trayectoria mediante un vector de fechas antes de variar el horizonte.

## Guarde los resultados para su réplica

```python
from tempfile import TemporaryDirectory
import json

with TemporaryDirectory() as folder:
    root = Path(folder)
    study.export(root / "runs.csv")
    table = study.export(root / "robustness.tex")
    report = study.export(root / "study.json")
    print(table.read_text(encoding="utf-8"))
    print(json.loads(report.read_text(encoding="utf-8"))["metadata"]["source_hashes"])
```

Sustituya el directorio temporal por una carpeta de su proyecto para conservar los archivos. El CSV contiene todos los intentos y el cuadro de LaTeX resume los resultados. El JSON añade ordenaciones, umbrales, calibración y versiones de software. Al cargar con `pm.load` se registran también las huellas digitales de los archivos y los parámetros modificados. Guarde los archivos originales del modelo junto al informe.

**Ejercicio.** Suponga que interesa saber si gana la mayoría. Aunque la proporción exacta de ganadores varía en más de 0.01 puntos porcentuales, ¿quedan sus extremos a distintos lados del 50%? Amplíe la banda de indiferencia y repita el ejercicio. Explique qué conclusiones dependen del criterio de clasificación.
