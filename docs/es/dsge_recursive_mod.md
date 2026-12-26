> 🇬🇧 [English](../dsge_recursive_mod.md) · 🇪🇸 Español

# Resolver un modelo de Dynare por iteración temporal global

Un archivo `.mod` puede contener la restricción de recursos, la ecuación
de Euler y el proceso de los choques. Un archivo complementario de PureMacro
indica la función de cada ecuación y las fechas de las decisiones. Las
ecuaciones originales permanecen en el archivo de Dynare, que también
se puede usar para calcular aproximaciones locales o trayectorias
deterministas.

## Una política de ahorro con solución exacta

Los ejemplos instalados `puremacro/dsge/_references/recursive_growth.mod` y
`recursive_growth.pm` incluyen este modelo con un estado estacionario y una
solicitud de simulación local. Use `read_mod` con el primer archivo para la
perturbación y `solve_recursive_mod` con el segundo para la política global.

Los hogares observan el capital heredado y el logaritmo de la productividad
actual antes de elegir el ahorro. La producción se reparte entre consumo y
ahorro. Con depreciación total y utilidad logarítmica la política exacta es
\(k_t=\alpha\beta y_t\). Al sustituirla en la ecuación de Euler se cancela
la producción futura. La fórmula también vale con productividad persistente.

Ejecute los dos bloques en secuencia. El primero define los textos de entrada.
El archivo complementario indica que se debe calcular
primero la producción y después el consumo mediante la restricción de recursos.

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

El segundo bloque escribe los archivos en un directorio temporal y carga
las ecuaciones sin resolver el estado estacionario.
Resuelve la ecuación en esperanza sobre una malla y contrasta la política
obtenida con la solución analítica en otra malla que incluye puntos entre nodos.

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

En una malla de evaluación de 25 por 23 puntos, el error absoluto máximo
del ahorro fue de aproximadamente 0.00000118 y el residuo absoluto máximo
de Euler de 0.0000270. Estas cifras corresponden a esta calibración y a
esta configuración numérica.

La política inicial fija el ahorro en 0.16 en todos los nodos. El argumento
`initial_policy=` de Python admite cualquiera de las formas compatibles con la
[iteración temporal](dsge_global.md). Para reutilizar una única compilación,
llame directamente a `solve_time_iteration(problem, initial_policy, ...)`.
Cada función de lectura o solución a partir del archivo carga su propia copia.
En `problem.metadata` se conservan las huellas digitales de las fuentes,
los parámetros y la correspondencia entre las ecuaciones de innovación y los
choques.

## Significado de las declaraciones

| Declaración | Significado |
| --- | --- |
| `use "growth.mod";` | Carga un archivo local relativo al archivo complementario o al directorio indicado en `base_dir=`. Si se pasa texto, se usa por defecto el directorio de trabajo. |
| `observe k(-1), a;` | El estado contiene el capital heredado y el valor observado del proceso actual, en ese orden. Use la convención normalizada de capital al final del periodo. |
| `choose k;` | Elige el ahorro actual. Si hay varios controles, enumérelos en el orden de la política. El ahorro de hoy es el capital heredado mañana. |
| `equation resources = "goods market";` | Asigna un alias a una ecuación de Dynare con nombre largo. El nombre entre comillas debe coincidir exactamente. Para una ecuación sin etiqueta, use `equation_1` directamente o asigne un alias a la primera fila con `equation resources = 1;`. |
| `identities production, resources;` | Cada ecuación debe determinar una sola variable contemporánea adicional por suma o resta, como en `c+k=y`. El compilador verifica la identidad original al reconstruirla. |
| `expect Euler;` | Enumera una ecuación por control. Se integra el residuo completo del lado izquierdo menos el derecho sobre las innovaciones futuras, incluida la política futura. |
| `innovation productivity, gaussian(e);` | Actualiza la observación con el choque de mañana y las variables endógenas de hoy. Por ejemplo, `a=rho*a(-1)+e` implica \(a_{t+1}=\rho a_t+e_{t+1}\). |
| `domain k(-1)=[.08,.35];` | Fija límites finitos y crecientes para cada coordenada observada. |
| `feasible c>0, k>0;` | Compara variables contemporáneas con constantes numéricas mediante `>`, `>=`, `<` o `<=`. Estas condiciones descartan valores inadmisibles. |
| `initial k=.16;` | Indica un valor inicial por control. También puede especificar la política en Python. |

Para imponer un intervalo cerrado declare `bounds k=[0,.35];`. Añada
`complementarity Euler, k;` para exigir un residuo esperado no negativo en
el límite inferior, no positivo en el superior y nulo en el interior.
Verifique el signo de la ecuación original. Sin esta correspondencia, los
límites restringen los controles factibles y la igualdad en esperanza se
mantiene en todo el intervalo.

## Alcance y evidencia

- Asigne cada ecuación dinámica una sola vez. Puede identificarla mediante
  una etiqueta, un nombre generado o un alias único. Los índices empiezan
  en uno tras la expansión de las macros y excluyen las filas `[static]`.
  Revise los índices al reordenar las ecuaciones. El analizador expande
  las variables locales del modelo en el archivo de Dynare.
  El archivo complementario admite declaraciones terminadas en punto y coma,
  comentarios de línea con `//` y `%`, y una instrucción final opcional
  `solve(method=time_iteration);`. Elija [perturbación, iteración temporal o
  proyección](dsge_methods.md) y especifique los ajustes numéricos en el
  archivo complementario o en Python. `read_recursive_mod` solo compila.
- Se admiten ecuaciones estacionarias con un adelanto y un rezago como
  máximo, sin variables auxiliares ni operadores explícitos `EXPECTATION` o
  `STEADY_STATE`. Declare como observado cada rezago que utilicen las
  identidades o ecuaciones en esperanza. Para identidades implícitas,
  información endógena o transiciones no gaussianas use funciones de Python.
- Cada observación contemporánea requiere una ecuación de innovación con un
  choque propio y solo variables endógenas rezagadas como entradas. Declare
  las varianzas en el modelo. La integración de Gauss–Hermite utiliza la
  matriz de covarianzas original, incluidas las correlaciones. El orden de
  cuadratura por defecto es 3. Se admiten órdenes del 1 al 100 y hasta
  10 000 nodos. En un modelo
  determinista omita las innovaciones y observe solo variables rezagadas.
  Los cambios paramétricos siguen las reglas de
  [read_mod](dsge_nonlinear.md).
- Las colas gaussianas se extienden más allá de todo rectángulo finito.
  Revise la masa de cuadratura que sale del dominio y repita el cálculo
  con un dominio más amplio, una aproximación más fina y otro
  `quadrature_order`. La concordancia en unos cuantos puntos no demuestra
  unicidad ni precisión global.
