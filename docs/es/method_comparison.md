> 🇬🇧 [English](../method_comparison.md) · 🇪🇸 Español

# ¿Cuánto cambia el ahorro al cambiar de método de solución?

[Descargar el cuaderno](tutorials/method_comparison.ipynb) · [Modelos dinámicos](dynamic_models.md)

Dos algoritmos coinciden en los activos del periodo siguiente en cada punto de la malla. ¿Es posible que ambos aproximen mal la decisión continua de ahorro? Primero compare tres órdenes de perturbación en un archivo de Dynare. Después resuelva el mismo modelo con métodos globales y un problema de los hogares en una malla finita de activos. Ejecute las celdas en orden. Los insumos son las ecuaciones del modelo, las probabilidades declaradas y los puntos de evaluación numérica.

## 1. Use directamente un archivo de Dynare

Para cada método evaluamos el residuo \(R_j(s_i)\) de cada ecuación \(j\) en cada punto \(s_i\). El mayor residuo absoluto es \(\max_{i,j} |R_j(s_i)|\). Un método puede converger en sus nodos y exceder la tolerancia en estos puntos.

Cargue `tagged_growth.mod` sin modificarlo. El archivo usa `[static]` para una condición de ahorro de largo plazo y `[dynamic]` para la ecuación de Euler. La comparación resuelve las ecuaciones con una misma calibración. Use `economy.run()` por separado para ejecutar la secuencia de comandos del archivo.

Para comparar únicamente métodos de perturbación, proporcione una matriz con los **niveles de las variables de estado rezagadas y, a continuación, las innovaciones actuales**. Respete el orden de declaración dentro de cada grupo. Con un DataFrame también se verifican los nombres de las columnas. La primera fila indica un capital heredado de 0.13, un logaritmo de la productividad rezagada de 0.01 y una innovación de 0.02. Son puntos de prueba en las unidades del modelo.

```python
from importlib.resources import files
import numpy as np
import pandas as pd
import puremacro as pm

refs = files("puremacro.dsge").joinpath("_references")
examples = files("puremacro.dp").joinpath("_examples")
economy = pm.load(refs.joinpath("tagged_growth.mod"))
points = pd.DataFrame({
    "k(-1)": [.13, .20],
    "a(-1)": [.01, .02],
    "e": [.02, -.03],
})
local = ("perturbation1", "perturbation2")
direct = economy.compare_methods(methods=(*local, "perturbation3"), points=points, audit_tol=.001)
print(direct.to_frame().to_string())
print(direct.differences)
assert direct.to_frame().passed.tolist() == [False, True, True]
```

Los tres órdenes dan una solución. En los dos puntos elegidos, el mayor residuo absoluto disminuye de 0.00642 en primer orden a 0.000943 en segundo orden y 0.000166 en tercero, aproximadamente. En los tres casos el máximo corresponde a la ecuación de producción en la fila cero. El umbral de 0.001 se expresa en las unidades de las ecuaciones originales. Cambiar su escala puede modificar el resultado de la prueba.

`direct.policies` contiene los niveles de las variables endógenas. `direct.residuals` evalúa las ecuaciones dinámicas originales. Integra el residuo no lineal respecto de las innovaciones gaussianas de mañana y mantiene fija la innovación de hoy. Use `quadrature_order` para cambiar el número de nodos de Gauss–Hermite por dirección independiente de los choques. El valor predeterminado es tres. La cuadratura por producto tensorial admite hasta 10 000 nodos. Revise `direct.metadata["covariance"]` porque un modelo sin escalas declaradas para los choques puede usar la matriz identidad. En cada punto se evalúa directamente el polinomio de Taylor.

## 2. Compare reglas locales y globales

Conserve **el mismo archivo de Dynare** y agregue un [archivo recursivo auxiliar](dsge_recursive_mod.md). Este último especifica qué observan los hogares, qué eligen y el dominio de aproximación. Se refiere al mercado de bienes por el número de la ecuación para conservar el espacio en la etiqueta original. Compare la huella digital del archivo de Dynare para verificar que sigue intacto.

Al solicitar `time_iteration` o `projection`, **todos** los métodos se evalúan en las coordenadas de `observe` del archivo auxiliar. Esta comparación admite perturbaciones de primer y segundo orden. El logaritmo de la productividad de hoy es la mitad de su rezago más la innovación actual. Transforme los dos puntos y compruebe si las decisiones locales de ahorro coinciden con el cálculo directo.

```python
growth = pm.load(refs.joinpath("tagged_growth.mod"),
                 companion=refs.joinpath("projection_growth.pm"))
assert growth.source_hashes["model"] == direct.metadata["source_hashes"]["model"]
observed = pd.DataFrame({
    "k(-1)": points["k(-1)"],
    "a": .5 * points["a(-1)"] + points["e"],
})
global_methods = ("time_iteration", "projection")
report = growth.compare_methods(
    methods=(*local, *global_methods), points=observed,
    audit_tol=1e-4,
)
assert report.metadata["initial_policy"] == "clipped perturbation2"
assert all(report.metadata["options"][m]["orders"] == [8, 4] for m in global_methods)
print(report.to_frame().to_string())
print(report.differences)
for m in local:
    np.testing.assert_allclose(report.policies[m].k, direct.policies[m].k, atol=1e-10, rtol=0)

exact = .33 * .95 * np.exp(observed.a) * observed["k(-1)"] ** .33
errors = {m: (p.k - exact).abs().max() for m, p in report.policies.items()}
print(errors)
assert all(errors[m] < 2e-6 for m in global_methods)
```

Con utilidad logarítmica y depreciación total, el ahorro óptimo es el 31.35% del producto. En estos puntos, los mayores errores absolutos de ahorro son de aproximadamente 0.00201 para el primer orden y 0.000296 para el segundo. Ambos métodos globales arrojan errores inferiores a 0.000001. En la ejecución de referencia, a partir de la regla cuadrática en una malla de 9 por 5, la iteración en el tiempo requirió 10 iteraciones y la proyección conjunta requirió 3 pasos de Newton.

El archivo auxiliar permite recuperar la producción y el consumo a partir del ahorro elegido. La verificación examina las ecuaciones restantes en esperanza, las condiciones de complementariedad para los límites declarados, la factibilidad y las salidas del dominio. Aquí `max_residual` mide el error de Euler escalado. Compare las filas **de un mismo informe**. El informe anterior verifica otro conjunto de ecuaciones.

Omita `points` para usar las pruebas predeterminadas en el interior y la frontera del dominio. Ambos métodos globales heredan los órdenes de la malla, la base, la tolerancia, el límite de iteraciones y la regla inicial por perturbación que haya declarado. Los ajustes numéricos en `options` prevalecen para cada método. Si no declaró la regla inicial, ambos parten de los valores iniciales del archivo auxiliar. Si tampoco los declaró, usan una regla de primer orden ajustada a los límites de los controles. Las reglas locales se evalúan sin ese ajuste.

## 3. Examine el costo de una malla finita de decisiones

En `bellman_saving.mod` el hogar elige el consumo y ahorra el resto. El ingreso tiene dos estados y la malla de activos tiene 121 nodos. La iteración sobre la función de valor (VFI) y la iteración sobre la función de política solo pueden elegir esos nodos. Primero verifique la ecuación de Bellman y la ganancia que se obtendría al elegir la mejor acción disponible en cada una de las 242 celdas.

Al agregar el método de la malla endógena (EGM), los tres métodos se evalúan con la **condición de Euler para una decisión continua**. Esta comparación requiere un problema estacionario de ahorro con un activo y con presupuesto y utilidad compatibles con EGM. El residuo normalizado mide la razón entre la utilidad marginal esperada y descontada de ahorrar y la utilidad marginal actual, menos uno. Se elimina la holgura permitida en ambos límites de activos. El extremo superior representa un tope al ahorro.

```python
saving = pm.load(examples.joinpath("bellman_saving.mod"))
grid = ("vfi", "policy_iteration")
discrete = saving.compare_methods(methods=grid, audit_tol=1e-8, strict=True)
print(discrete.to_frame().to_string())
assert discrete.differences.max_abs.max() == 0

continuous = saving.compare_methods(methods=(*grid, "egm"), audit_tol=.001)
results = continuous.to_frame()
print(results.to_string())
i = int(results.loc["vfi", "worst_point"])
print(continuous.points.iloc[i])
for m, policy in continuous.policies.items():
    print(m, policy.iloc[i].to_dict())
assert results.converged.all()
assert results.passed.tolist() == [False, False, True]
```

Ambos métodos discretos resuelven el problema finito de Bellman con errores inferiores a `1e-8`. Con activos de 8.45 e ingreso de 1.30 eligen un ahorro de aproximadamente 8.235. EGM permite elegir 8.352 entre nodos contiguos. El máximo error de Euler normalizado es aproximadamente 0.269 para cada regla discreta y 0.000164 para EGM. Los tres métodos convergieron. Solo EGM satisface en este ejemplo la meta de precisión continua de 0.001.

```python
import matplotlib.pyplot as plt

high = continuous.points.z == 1.3
fig, ax = plt.subplots(figsize=(7, 3))
for m, style in [("vfi", "o"), ("egm", "-")]:
    policy = continuous.policies[m]
    ax.plot(continuous.points.a[high], policy.loc[high, "c"], style,
            label=m, markersize=3)
ax.set(xlabel="a", ylabel="c", title="z = 1.30")
ax.legend()
fig.tight_layout()
plt.show()
```

**Pruebe una malla más fina.** Vuelva a cargar el mismo archivo con `params={"nodes": 241}` y repita ambas verificaciones. ¿Cómo cambian el mayor error de Euler y su ubicación? Un error de Bellman pequeño indica precisión para las acciones disponibles. El ejercicio permite evaluar qué tan bien aproximan esas acciones las decisiones del modelo económico.

## 4. Conserve los resultados

`solve_seconds` registra el tiempo transcurrido en una ejecución, incluida la inicialización propia de cada método. Excluye la preparación común y la verificación independiente. Las iteraciones tienen un costo distinto según el algoritmo. Las comparaciones de programación dinámica usan NumPy y omiten el cálculo de la distribución estacionaria. Requieren un problema estacionario a precios fijos sin riesgo agregado, sorteos condicionales ni choques de preferencias.

`differences` registra la mayor diferencia absoluta entre cada par de reglas calculadas y evaluadas, en las unidades originales de cada variable. `point` indica la fila correspondiente de `points`, contando desde cero. Si el error excede la tolerancia, la regla sigue disponible para examinarla. Si falla la solución, la causa queda en `detail` y se omiten las diferencias con ese método. Use `strict=True` para que se genere una excepción al terminar todos los intentos. El atributo `report` de la excepción conserva el informe.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import json

with TemporaryDirectory() as folder:
    path = continuous.export(Path(folder) / "saving.json")
    saved = json.loads(path.read_text(encoding="utf8"))
    assert saved["metadata"]["source_hashes"] == saving.source_hashes
    print(saved["metadata"]["metric"], saved["passed"])
```

Para conservar el JSON, indique una ruta nueva fuera de la carpeta temporal. El archivo incluye las huellas digitales de las fuentes, la calibración, los ajustes, las coordenadas, las mediciones y los errores. Los objetos de solución de cada método permanecen disponibles en `report.solutions` durante la sesión.
