> 🇬🇧 [English](../model_validation.md) · 🇪🇸 Español

# ¿Cuánta confianza merece una política?

Use un entorno nuevo con Python 3.11 o posterior. Esta página requiere PureMacro 7.1 o posterior. Ejecute `python -m pip install -U "puremacro>=7.1"` o, si descargó el paquete, `python -m pip install ./NOMBRE.whl` desde su carpeta, con el nombre de ese archivo. Los ejemplos usan los modelos incluidos y funcionan fuera del repositorio.

## Diagnóstico antes de un cálculo costoso

Cargue un problema de crecimiento y pruebe un método inadecuado a propósito. La implementación de EGM para el problema de ahorro con ingresos inciertos requiere un presupuesto afín en los activos. La tecnología del planificador depende del capital de forma no lineal.

```python
from importlib.resources import files
import puremacro as pm

examples = files("puremacro.dp").joinpath("_examples")
source = examples.joinpath("growth.mod")
model = pm.load(source, params={"nodes": 101})
print(model.diagnose())
probe = model.diagnose(method="egm")
print(probe)
assert not probe.passed
```

`load` rechaza los errores de sintaxis. Una vez leído el modelo, `diagnose` examina el método propuesto sin calcular una política dinámica. Lea los mensajes de cobertura. Una matriz de pagos grande puede superar el límite del diagnóstico. Para esfuerzo continuo se toman tres puntos y para precios se prueban los extremos del intervalo. Un archivo de Dynare puede requerir resolver el estado estacionario. El rango estático es una prueba numérica local. Una normalización ausente o una raíz unitaria también pueden explicar una dirección débil.

## Compare la precisión en dos mallas

La tolerancia siguiente equivale a 0.005 unidades de capital. La solución con 101 nodos cumple la condición de optimalidad discreta pero cambia demasiado al añadir nodos.

```python
solution = model.solve(method="policy_iteration")
print(solution.report())
fine = pm.load(source, params={"nodes": 201}).solve(method="policy_iteration")
check = solution.validate(refined=fine, policy="k(+1)",
                          tolerances={"refinement": .005},
                          required=["optimality", "refinement"])
print(check)
assert not check.passed and solution.validate().passed
```

`validate()` devuelve un informe estructurado y `report()` lo muestra en texto. La aprobación se limita a las pruebas realizadas. Las advertencias y las pruebas no disponibles siguen visibles. Use `required` para exigir pruebas concretas. `strict=True` o `check.require()` genera una excepción si falla el informe. Se rechazan tolerancias desconocidas. Los límites son absolutos en las unidades indicadas, salvo `bellman` y `optimality`, que se dividen por la escala de la función de valor cuando su rango intercuartílico es menor que 1 o mayor que 100. `market` es el valor de su expresión `clear`, así que en un modelo escrito en unidades monetarias declare un cociente, como `K/(L*k) - 1`, y no una diferencia. Reducir la tolerancia de iteración no añade puntos a la malla. Un informe solo se aprueba si se ejecutó alguna prueba de la decisión del hogar. Cuando una solución no ofrece ninguna, el encabezado dice `NOT VERIFIED (optimality not checked)` y `passed` es falso.

La comparación admite soluciones estacionarias con un estado endógeno y el mismo archivo de programación dinámica. Mantenga fijos el proceso de choques y la calibración salvo el número de nodos. Se interpola la política fina en los nodos originales. Úsela para cantidades continuas. Para fechas de decisiones discretas use `dp.refine_decision`. Una diferencia pequeña aporta evidencia de estabilidad, aunque un error común de especificación puede afectar ambas soluciones.

## Conserve los resultados fallidos

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import json

with TemporaryDirectory() as folder:
    path = check.export(Path(folder) / "growth.json")
    evidence = json.loads(path.read_text(encoding="utf-8"))
    assert evidence["metadata"]["source_hashes"] == model.source_hashes
    print(evidence["metadata"]["versions"])
    print([c for c in evidence["checks"] if c["status"] == "fail"])
```

El directorio temporal permite repetir el ejemplo. Use `solution.export("run-001.json")` para guardar un archivo permanente. La función protege los archivos existentes. Exporte el informe para conservar la comparación y sus tolerancias. El registro incluye versiones, huellas SHA-256 de las fuentes, parámetros, opciones de cálculo y resultados de las pruebas. Guarde también los archivos originales. El informe no reconstruye funciones arbitrarias de Python. Revise parámetros, innovaciones y objetivos de estimación antes de compartirlo. Si cambia un archivo incluido en Dynare, vuelva a cargar el modelo.

## Compruebe las condiciones económicas

```python
household = pm.load(examples.joinpath("household.mod")).solve()
print(household.validate(required=["euler", "stationarity"], strict=True))
portfolio = pm.load(examples.joinpath("portfolio.mod")).solve()
print([c for c in portfolio.validate().checks if c.status == "fail"])
assert portfolio.raw.converged and not portfolio.validate().passed
```

El informe de un activo comparte las pruebas de `puremacro.validation.audit_result`, incluida la desigualdad de Euler en el límite de endeudamiento y la evolución de la distribución durante un periodo. Las mallas endógenas son más precisas en los nodos, así que el informe incluye también `euler_between_nodes`, la mayor violación a mitad de camino entre ellos. Se muestra como advertencia cuando supera el límite de Euler y suele señalar la celda en la que el límite de endeudamiento deja de ser vinculante: añada nodos allí. El de dos activos evalúa además carteras intermedias entre nodos. En esta malla gruesa el algoritmo converge pero la mayor violación intermedia ronda 0.072 frente a una meta de 0.01. [Refine la cartera](dp_portfolio.md) y examine la masa en la cota superior por separado: el 0.101 % de los hogares está en el extremo de su malla ilíquida, justo por encima del límite, así que la solución emite un aviso.

| Resultado | Qué revisar |
| --- | --- |
| Bellman discreto | `bellman` recoge el residuo del algoritmo. `optimality` vuelve a calcular la mejor decisión en mallas estacionarias de hasta dos millones de entradas, y en todas las edades de un ciclo de vida de cualquier tamaño. Algunos métodos solo ofrecen el residuo registrado. Ambos se refieren a la malla elegida: `grid_error` recuerda que el error de la propia malla exige `refined=`. |
| Ciclo de vida, decisiones discretas y tiempo continuo | Los ciclos de vida resueltos por EGM informan de `euler` en cada edad. EGM con una decisión discreta muestra la mayor ganancia posible con otra opción u otro nodo de ahorro, como proporción del consumo (límite 0.01). Las soluciones en tiempo continuo muestran el residuo de la ecuación HJB con diferencias a contracorriente y el de la condición de primer orden. |
| Mallas de activos | `upper_mass` es la proporción de hogares en el último nodo de una malla de cantidades: la mayor entre edades en un ciclo de vida, y la media de la trayectoria simulada con riesgo agregado. Por encima de 0.001 el informe falla y `solve()` avisa: es la malla, y no el hogar, la que limita la riqueza. Amplíe la malla por arriba. Si la cota forma parte de la economía del modelo, use `tolerances={"boundary_mass": 1}`. |
| Uno o dos activos | `euler` utiliza condiciones marginales normalizadas. La prueba de carteras toma hasta 32 intervalos por eje. La masa en el extremo superior se trata en la fila sobre mallas de activos. |
| Dynare | Las pruebas locales cubren determinación y ecuaciones lineales cuando están disponibles. `compare()` evalúa los residuos KKT globales y la permanencia en el dominio. Los errores locales aparecen aparte. |
| Hogares heterogéneos, generaciones y mercados | Revise los errores de mercados y recursos, las discrepancias terminales y las restricciones de crédito cuando correspondan. El resumen utiliza los residuos económicos registrados. Declare diferencias con signo como `treasury=revenue-rebate;`. |
| Bienestar | Lea juntas las proporciones que ganan, pierden y quedan sin clasificar. Reduzca la tolerancia del cálculo y varíe el umbral antes de interpretar la reforma. |

## Averigüe qué distinguen los datos

```python
jobs = pm.load(examples.joinpath("job_flows.mod"))
print(jobs.diagnose(parameters=["beta", "find"], moments=["U"]))
fit = jobs.estimate(bounds={"beta": (.90, .98)}, targets={"U": .17})
print(fit.report())
assert fit.rank == 0 and not fit.validate().passed
```

Dos parámetros con un solo momento incumplen la condición de orden. Incluso con un parámetro, el desempleo puede ser localmente insensible a la paciencia. Con rango cero la estimación no informa sobre ese parámetro en este punto. Para automatizar use `puremacro-dp job_flows.mod --fit design.json --format json --require-identified`. El código 2 indica rango insuficiente, el 1 un error de ejecución y el 0 una ejecución satisfactoria. El rango local completo no garantiza identificación global. [Diseñe una estimación](dp_estimation.md) o [compare cuatro métodos](methods_lab.md).
