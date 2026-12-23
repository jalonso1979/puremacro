> 🇬🇧 [English](../dp_modfiles.md) · 🇪🇸 Español

# Programas dinámicos en un archivo `.mod`

Escriba el objetivo y las restricciones del hogar o de la empresa como
ecuaciones y resuelva el archivo con `puremacro.dp.solve_mod`. Las declaraciones
se compilan al mismo [`dp.Model`](dp.md) y usan los mismos métodos VFI, EGM y HJB.
El resultado habitual es un `DPSolution`. Con `equilibria=enumerate` se obtiene
un `EquilibriumSet`. Consulte [equilibrios de búsqueda y decisiones de jubilación](dp_decisions.md)
para las transiciones aleatorias, las estrategias mixtas y las comparaciones entre mallas.

Es **el lenguaje de programación dinámica de Puremacro con sintaxis inspirada
en Dynare**. No es un sistema DSGE ejecutable por Dynare. Para archivos DSGE de
Dynare utilice `puremacro.dsge.load_mod`.

Los [tutoriales de modelos dinámicos](dynamic_models.md) incluyen [búsqueda continua con transiciones categóricas](dp_categorical.md) y [derivadas de equilibrio](dp_sensitivity.md). Para [reformas de pensiones](olg_reform.md) use el lector específico `dp.solve_olg`.

## Escriba la decisión y la ley de movimiento

Una máquina genera beneficios según su desgaste actual. Reemplazarla cuesta cuatro unidades hoy y deja el desgaste en cero el siguiente periodo. Si la empresa conserva la máquina, el desgaste aumenta en uno, hasta cuatro. La empresa elige la acción y la ecuación determina el estado futuro.

```text
parameters beta cost;
beta = .95; cost = 4;
state wear = [0, 1, 2, 3, 4];
discrete replace = [0, 1];
bellman;
  choose replace;
  profit = 5 - wear - cost*replace;
  maximize profit;
end;
transitions;
  wear(+1) = (1-replace)*min(wear+1, 4);
end;
solve(method=policy_iteration, tol=1e-10);
```

```python
from importlib.resources import files
from puremacro import dp

maquina = files("puremacro.dp").joinpath("_examples/replacement.mod").read_text()
print(dp.explain_mod(maquina))
for costo in [2, 4, 8]:
    s = dp.solve_mod(maquina, params={"cost": costo})
    print(costo, s.grids["wear"][s.policy("replace")[:, 0] == 1].min())
```

Los umbrales de reemplazo son **1, 2 y 3**, respectivamente. Con un costo de cuatro, las cinco decisiones óptimas coinciden con la evaluación independiente de las 32 políticas estacionarias. La máquina pasa repetidamente por los niveles de desgaste 0, 1 y 2. La tasa de reemplazo de largo plazo es un tercio y se obtiene con `s.mean("replace")` para esa calibración. Para consultar las decisiones, los tiempos y el método antes de resolver un archivo, use `puremacro-dp maquina.mod --explain`.

Para políticas sobre una malla, la distribución estacionaria indica qué fracción del tiempo pasa la población en cada estado a largo plazo. La distribución inicial es uniforme por defecto. PureMacro identifica cada clase cerrada y la pondera por la probabilidad de acabar en ella. Así obtiene también el promedio sobre las fases de un ciclo periódico de reemplazo. En la función `puremacro.vfi.stationary_distribution` se puede indicar otra población inicial con `mu0`. El valor predeterminado `max_iter=None` resuelve el sistema directamente. Con un límite entero de iteraciones, la distribución obtenida al avanzar periodo a periodo o el promedio de un ciclo completo detectado debe coincidir con la solución dentro de `tol` antes de agotar ese límite.

`maximize` recibe el beneficio de un periodo. El método añade el valor de continuación esperado y descontado. Declare un estado futuro de libre elección con `choose a(+1);`. Si hay una acción discreta, inclúyala en la misma lista, separada por una coma. La transición admite estados y choques actuales, la acción presente y estados futuros elegidos libremente. El estado resultante debe pertenecer a la malla. Las acciones que llevan fuera de ella son inviables. Se admiten métodos estacionarios sobre malla y la inducción hacia atrás de VFI.

En una malla estacionaria de NumPy, `policy_iteration` evalúa cada política resolviendo su sistema lineal disperso y luego elige nuevas acciones. Consulte `s.raw.bellman_residual` y `s.raw.value_error_bound`. Con probabilidades de transición que suman uno, la cota es el residuo dividido entre uno menos el factor de descuento. Mide el error sobre **esa malla**. Para examinar el error de discretización puede comparar el ahorro con la solución analítica del modelo de crecimiento distribuido con el paquete.

```python
import numpy as np

crecimiento = files("puremacro.dp").joinpath("_examples/growth.mod").read_text()
for nodos in [51, 101, 201]:
    s = dp.solve_mod(crecimiento, params={"nodes": nodos}, method="policy_iteration")
    exacta = .36 * .95 * s.grids["k"]**.36
    print(nodos, np.max(np.abs(s.policy("k(+1)")[:, 0] - exacta)))
```

Los errores máximos de ahorro son 0.0179, 0.0120 y 0.00646 unidades de capital. En las tres mallas el residuo de Bellman es menor que 4 × 10⁻¹⁵. Véase también la [lección de QuantEcon sobre programación dinámica discreta](https://python-advanced.quantecon.org/discrete_dp.html).

## Combinar ahorro y jubilación irreversible

En `retirement.mod`, el hogar decide cuánto ahorrar y si se jubila. La ecuación `retired(+1) = retire` registra la decisión para el siguiente periodo. La restricción `retire >= retired` impide volver a trabajar después de jubilarse. El ingreso corriente es el salario si trabaja y la pensión si se jubila. El modelo tiene cinco periodos y se resuelve por inducción hacia atrás con valor terminal cero.

```python
jubilacion = files("puremacro.dp").joinpath("_examples/retirement.mod").read_text()
for pension in [1, 1.25]:
    s = dp.solve_mod(jubilacion, params={"pension": pension})
    print(s.mean("retire"))
```

En esta calibración determinista la cohorte comienza trabajando y sin activos. Con una pensión de 1 se jubila en el cuarto periodo. Si la pensión sube a 1.25, se jubila en el tercero. La política especifica también el ahorro y la jubilación en los estados que la cohorte nunca visita.

## Un modelo VFI completo

Guarde el texto como `growth.mod` para usar los comandos de la terminal. El ejemplo de Python lee el modelo equivalente incluido en PureMacro. Use `dp.solve_mod("growth.mod")` para resolver su archivo modificado.

```text
parameters beta alpha;
beta = 0.95;
alpha = 0.36;
state k = geomspace(0.01, 2.0, 300);
model(name='Crecimiento por iteración de la función de valor');
  c = k^alpha - k(+1);
  reward = log(c);
end;
constraints; c > 0; end;
solve(method=vfi, tol=1e-9, distribution=false);
```

```python
from importlib.resources import files
from puremacro import dp

examples = files("puremacro.dp").joinpath("_examples")
sol = dp.solve_mod(examples.joinpath("growth.mod").read_text())
print(sol.summary())
consumo = sol.policy("c")
capital_siguiente = sol.policy("k(+1)")
```

`k` es el capital actual y `k(+1)` es la elección de capital del siguiente
periodo. El compilador construye el problema de Bellman. Con utilidad
logarítmica y depreciación completa, la política continua exacta es
`k_next = alpha*beta*k**alpha`; la malla discreta introduce error numérico.

```bash
puremacro-dp growth.mod --check
puremacro-dp growth.mod
python -m puremacro.dp growth.mod --param beta=0.97
```

`--check` valida y compila sin resolver. No certifica convergencia, precisión de
la malla ni validez económica.

## Ahorro con riesgo de ingresos

```text
parameters beta gamma r w;
beta = 0.96; gamma = 2; r = 0.02; w = 1;
state a = 40*linspace(0, 1, 120)^2;
exogenous z = rouwenhorst(rho=0.9, sigma=0.15, n=5);
model;
  c = (1+r)*a + w*exp(z) - a(+1);
  reward = crra(c, gamma);
end;
constraints; c > 0; end;
aggregates; A = a; C = c; end;
solve(method=egm, tol=1e-9);
```

EGM calcula políticas continuas entre nodos bajo las restricciones de presupuesto
y preferencias del compilador existente. `method=vfi` utiliza búsqueda discreta.
Varias declaraciones `state` y una elección `discrete` permiten los problemas
multidimensionales que admite VFI.

Para EGM de un activo, el solucionador verifica el presupuesto afín a partir
de las ecuaciones, incluidos los alias locales, y comprueba el coeficiente del
activo futuro por separado de la escala del ingreso. No se admiten términos
no lineales ni restricciones adicionales sólo porque desaparezcan en los nodos
de la malla. Se permiten funciones personalizadas del ingreso exógeno; use VFI
para otras funciones de activos o restricciones. Consulte las
[restricciones de EGM de un activo](dp.md).

```python
household = files("puremacro.dp").joinpath("_examples/household.mod").read_text()
modelo = dp.load_mod(household)  # valida sin resolver
egm = dp.solve_mod(household)
vfi = dp.solve_mod(household, method="vfi", tol=1e-10)
alternativo = dp.solve_mod(household, params={"r": 0.01})
```

Las opciones Python prevalecen sobre las del archivo. Los parámetros sustituidos
se aplican antes de evaluar calibraciones y mallas dependientes; deben estar
declarados en el archivo. `modelo.solve(...)` usa los valores predeterminados
de la API Python, mientras que `solve_mod` aplica explícitamente el comando del
archivo.

## Declaraciones

| Declaración | Significado |
|---|---|
| `parameters beta gamma; beta=.96; gamma=2;` | Declarar y calibrar una sola vez, en orden de dependencia. Se admiten vectores de parámetros por edad. |
| `state a = linspace(0,40,120);` | Estado endógeno con malla finita y creciente. Su valor siguiente se elige salvo que lo determine una transición. |
| `bellman; choose a(+1), h; maximize log(c); end;` | Liste las decisiones e indique el pago corriente. Defina las expresiones locales como `c` antes de `maximize`. |
| `transitions; retired(+1) = retire; end;` | Actualización determinista en la malla declarada. |
| `continuous search = [0,1];` | Un control acotado para la decisión con sorteo categórico. |
| `transitions; g(+1) ~ categorical([p,1-p]); end;` | Una probabilidad por nivel en el orden declarado para `g`. |
| `transitions; job(+1) ~ bernoulli(p); end;` | Probabilidad de pasar al estado 1 dadas las decisiones actuales, con un estado binario. |
| `exogenous z = ar1(rho=.9,sigma=.2,n=5);` | AR(1) gaussiano; Tauchen por defecto. También `tauchen(...)` y `rouwenhorst(...)`; este último reproduce exactamente `rho` y la varianza. Tauchen avisa cuando `n` es demasiado pequeño para lograrlo. |
| `exogenous z = markov([.5,1.5],[.9,.1; .2,.8]);` | Cadena de Markov explícita con matriz de transición por filas. |
| `discrete h = [0,1];` | Una elección discreta contemporánea. |
| `taste_shocks = sigma_h;` | Choques EV1 para el solver EGM con elección discreta. |
| `model; c=...; reward=...; end;` | Expresiones locales y un único objetivo; también se admite `# c=...`. |
| `constraints; c > 0; end;` | Condiciones de factibilidad. |
| `aggregates; A=a; C=c; end;` | Integrales bajo la distribución calculada, respetando la temporalidad declarada. |
| `price r=[-.01,.04]; clear=A-K_demand;` | Intervalo de un precio de equilibrio y residuo escalar de vaciado de mercado. La demanda debe estar definida con parámetros y expresiones locales. |
| `discount patience;` | Usar `patience` como factor de descuento en lugar de `beta`. |
| `horizon=30; survival=full(30,.99);` | Horizonte finito y supervivencia opcional; `age` comienza en cero. |
| `terminal=...; newborns=...;` | Arreglos opcionales con las dimensiones de `Model.horizon`. |
| `control c; drift a=r*a+z-c; discount_rate rho;` | Tiempo continuo mediante HJB; los choques usan `jump(valores, tasas)`. |
| `solve(method=egm,tol=1e-9);` | Comando final opcional, ejecutado únicamente por `solve_mod`. |

La calibración admite aritmética, `^`, arreglos, parámetros anteriores,
`linspace`, `geomspace`, `logspace`, `full`, `exp`, `log`, `sqrt`, `abs` y
`min`/`max` binarios. Las columnas de matrices requieren comas; los puntos y
coma separan filas. También se admiten listas anidadas. El lector limita los
arreglos de calibración y las matrices AR(1) a un millón de elementos; la API
Python permite construir entradas mayores. El producto de varias cadenas
independientes puede ser grande.

`solve` admite `method`, `backend`, `tol`, `howard`, `max_iter`, `distribution`,
`xtol` y `max_evals`, según el método. Para la [enumeración de equilibrios](dp_decisions.md)
use solo `equilibria=enumerate`, con `method=policy_iteration` opcional
y `ties=pure` (por defecto) o `ties=mix`. Se rechazan opciones
explícitas que serían ignoradas: `backend` y `howard` con EGM/HJB; `tol`,
`max_iter` y `howard` en horizontes finitos; y `xtol`/`max_evals` sin precios de
equilibrio. Los horizontes finitos y los equilibrios requieren distribución,
por lo que rechazan `distribution=false`. Las opciones Python se validan
después de combinarlas con las del archivo; las omitidas conservan los valores
predeterminados habituales. Véase la [guía DP](dp.md).
Los modelos con riesgo agregado/Krusell–Smith siguen disponibles mediante la
API Python; no forman parte de esta gramática de archivo.

Los comentarios usan `//`, `%` o `/* ... */`. Cada declaración termina en punto
y coma. Los errores identifican el archivo y la línea de la declaración. No se
ejecutan scripts Python/MATLAB, macros, inclusiones ni comandos desconocidos.
Las funciones económicas propias se registran explícitamente mediante
`dp.load_mod(source, functions={"tax": mi_impuesto})`, con el contrato existente
de `Model.functions`; el archivo no puede definirlas ni importarlas.

## Ejemplos y evidencia

El paquete instalado incluye `growth.mod`, `household.mod`, `lifecycle.mod`, `replacement.mod`, `retirement.mod`, `search.mod`, `training.mod`, `training_insurance.mod` y `job_savings.mod`.

```python
from importlib.resources import files
from puremacro import dp

texto = files("puremacro.dp").joinpath("_examples/household.mod").read_text()
sol = dp.solve_mod(texto)
```

Las pruebas comparan archivos con declaraciones Python en VFI, EGM y HJB,
enumeran un máximo de Bellman de dos estados de forma independiente, verifican
la decisión de la última edad y contrastan crecimiento con su solución cerrada.
Son comprobaciones numéricas y del compilador, no validación empírica. Consulte
las [auditorías de resultados](result_audits.md) y refine las mallas explícitamente.
