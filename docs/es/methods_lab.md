> 🇬🇧 [English](../methods_lab.md) · 🇪🇸 Español

# Un modelo, cuatro métodos

[Descargar el cuaderno](tutorials/methods_lab.ipynb) · [Verificar una solución](model_validation.md)

Un planificador debe reconstruir el acervo de capital tras una pérdida. ¿Cuánto conviene invertir? Compare cuatro respuestas con una política exacta. Después imponga una inversión mínima y calcule su costo en bienestar. Ejecute las celdas en orden con PureMacro, NumPy y Matplotlib.

## Fije primero la economía

Retome el [problema de crecimiento del capítulo 1](course_growth.md). La utilidad es logarítmica, la depreciación es completa y la productividad vale uno. El capital heredado es `k(-1)` en Dynare y `k` en el archivo de Bellman. Las decisiones correspondientes son `k` y `k(+1)`.

\[
y=k^\alpha,\quad c=y-k',\quad g(k)=\alpha\beta y,\quad
k^*=(\alpha\beta)^{1/(1-\alpha)} .
\]

Mida el **error absoluto del capital siguiente** en 401 puntos comunes. Las mallas de cálculo pueden diferir. Aquí no hay choques de ingreso ni error de cuadratura.

```python
from importlib.resources import files
from time import perf_counter
import matplotlib.pyplot as plt
import numpy as np
import puremacro as pm

refs = files("puremacro.dsge").joinpath("_references")
dp_file = files("puremacro.dp").joinpath("_examples/growth.mod")
model = pm.load(refs.joinpath("planner.mod"))
print(model.diagnose(strict=True))
alpha, beta = .36, .95
kstar = (alpha * beta)**(1 / (1 - alpha))
k = np.linspace(.05, .4, 401)
exact = alpha * beta * k**alpha
print(kstar, exact[[0, -1]])
```

## Una tangente y una política no lineal

`planner.mod` contiene la restricción de recursos, la producción y la ecuación de Euler. PureMacro resuelve localmente estas ecuaciones compatibles con Dynare. El archivo complementario `planner.pm` declara el dominio y la decisión para la iteración temporal global. La pendiente de la política lineal en el punto fijo es \(\alpha\). ¿En qué extremo del intervalo espera el mayor error de linealización?

```python
started = perf_counter()
local = model.solve()
local_seconds = perf_counter() - started
print(local.report())
started = perf_counter()
pair = model.compare(orders=(15,), tol=1e-9, strict=True)
pair_seconds = perf_counter() - started
linear = pair.first_order_policy(k[:, None])[:, 0]
global_rule = pair.global_solution(k[:, None])[:, 0]
np.testing.assert_allclose(linear, kstar + alpha*(k-kstar), atol=1e-9)
print(pair.report())
```

La comparación estricta exige que la solución global pase las pruebas. El informe también indica dónde la aproximación local incumple las ecuaciones no lineales. Su excelente ajuste en el estado estacionario corresponde al punto de expansión.

## Búsqueda exhaustiva en una malla

`growth.mod` declara el objetivo en lugar de la ecuación de Euler. Cada actualización de la función de valor maximiza sobre toda la malla de capital. La interpolación lineal permite comparar las políticas en los mismos puntos. Las decisiones originales son discretas.

```python
started = perf_counter()
bellman = pm.load(dp_file, params={"nodes": 401}).solve()
vfi_seconds = perf_counter() - started
x = bellman.grids["k"]
discrete = np.interp(k, x, bellman.policy("k(+1)")[:, 0])
print(bellman.report())
assert bellman.validate(required=["optimality"]).passed
```

## Invierta la ecuación de Euler

El método de la malla endógena (EGM) para hogares admite un presupuesto afín en activos. Aquí la producción es no lineal. Programe directamente el paso de EGM para este modelo. Fije el capital de mañana \(x\), evalúe el consumo futuro e invierta la ecuación de Euler para obtener el consumo y la producción implícita de hoy.

\[
c_t=\frac{c_{t+1}(x)}{\beta\alpha x^{\alpha-1}},\qquad
y_t=x+c_t .
\]

Interpole \(x\) en función de la **producción**. En este ejemplo el ahorro es lineal en la producción. Verifique la cobertura antes de interpolar para evitar que se usen en silencio los valores de los extremos.

```python
def planner_egm(x, alpha, beta):
    output = x**alpha
    c = .5 * output
    for iteration in range(1, 201):
        c_now = c / (beta * alpha * x**(alpha-1))
        resources = x + c_now
        assert np.all(np.diff(resources) > 0)
        assert resources[0] <= output.min() and resources[-1] >= output.max()
        save = np.interp(output, resources, x)
        update = output - save
        if np.max(abs(update-c)) < 1e-12:
            return save, iteration
        c = update
    raise RuntimeError("EGM failed to converge")

started = perf_counter()
egm, steps = planner_egm(k, alpha, beta)
egm_seconds = perf_counter() - started
print(steps, max(abs(egm-exact)))
```

## Compare errores y tiempos

El reloj mide una ejecución en su equipo. El tiempo global incluye la inicialización local y la verificación. El de EGM solo cubre el ciclo especializado. Los tiempos corresponden a estos procedimientos concretos. La gráfica muestra un mínimo de \(10^{-15}\) para visualizar los errores.

```python
rules = {"Local": linear, "Global": global_rule, "VFI": discrete, "EGM": egm}
seconds = [local_seconds, pair_seconds, vfi_seconds, egm_seconds]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
for (label, g), cost in zip(rules.items(), seconds):
    gap = abs(g-exact)
    print(f"{label:7} {cost:.4f} s   max |error| {gap.max():.3g}")
    ax[0].plot(k, g, label=label)
    ax[1].semilogy(k, np.maximum(gap, 1e-15), label=label)
for axis in ax:
    axis.axvline(kstar, ls=":", color="0.3")
    axis.set_xlabel("k")
ax[0].set_ylabel("g(k)")
ax[1].set_ylabel("|g(k) − αβ k^α|")
ax[0].legend(frameon=False)
plt.show()
assert max(abs(egm-exact)) < 1e-10
assert max(abs(global_rule-exact)) < 1e-6
assert max(abs(discrete-exact)) < max(abs(linear-exact))
```

Los errores máximos típicos son 0.0214 para la tangente, alrededor de 0.0017 para VFI, menos de \(10^{-6}\) para la política global y menos de \(10^{-10}\) para EGM. Con poco capital la curvatura de la política explica el mayor error local. VFI resuelve con mucha precisión la ecuación discreta de Bellman aunque la política conserve un error de aproximación visible.

## Una inversión mínima obligatoria

Conserve las ecuaciones y cambie el archivo complementario. Este asocia la condición de Euler con \(k'\geq0.15\) y fija una cota superior numérica de 0.4 que nunca se alcanza con la política exacta. En el mínimo el hogar preferiría ahorrar menos. El costo marginal del ahorro puede superar el beneficio. Examine allí el residuo de complementariedad (KKT).

```python
floor = .15
restricted = pm.load(refs.joinpath("planner_floor.pm"))
bounded = restricted.compare(audit_tol=.002, strict=True)
target = np.maximum(exact, floor)
policy = bounded.global_solution(k[:, None])[:, 0]
kink = (floor/(alpha*beta))**(1/alpha)
assert floor < kstar and kink < floor
assert min(linear) < floor and min(policy) >= floor-1e-10
assert max(abs(policy-target)) < .002
print(kink, bounded.comparison[["max_residual", "max_kkt_residual"]])
```

La restricción se activa por debajo de \(k\approx0.10133\). Cualquier capital factible para mañana supera ese umbral. Desde mañana el hogar sigue la política óptima sin restricción. La regla exacta de hoy es \(\max\{0.15,g(k)\}\). Este razonamiento depende de la calibración.

## Bienestar en unidades de consumo

El valor sin restricción es \(A+B\log k\), con \(B=\alpha/(1-\alpha\beta)\). Calcule la diferencia en utilidad corriente más el cambio en el valor futuro descontado con las dos decisiones **exactas**. Un cambio proporcional permanente de \(\exp((1-\beta)\Delta V)-1\) en el consumo inicial de referencia produce el mismo cambio en utilidad de por vida.

```python
B = alpha/(1-alpha*beta)
gain = np.log((k**alpha-target)/(k**alpha-exact)) + beta*B*np.log(target/exact)
cev = 100*np.expm1((1-beta)*gain)
print(cev[0], cev[-1])
assert cev[0] < 0 and (cev[k >= kink] == 0).all()
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
ax[0].plot(k, exact, "--", color="0.4", label="αβ k^α")
ax[0].plot(k, policy, color="#006c72", label="KKT")
ax[0].set(xlabel="k", ylabel="g(k)")
ax[0].legend(frameon=False)
ax[1].plot(k, cev, color="#a94720")
ax[1].set(xlabel="k", ylabel="CEV (%)")
ax[1].axvline(kink, ls=":", color="0.3")
plt.show()
```

Con capital inicial de 0.05, el mandato cuesta alrededor de **0.155% del consumo de por vida**. En el estado estacionario el costo es cero. Un análisis limitado a su entorno inmediato pasaría por alto a los hogares que asumen el costo.

**Ejercicio.** Eleve el mínimo por encima del capital estacionario. ¿Qué paso del cálculo de bienestar deja de ser válido? La restricción puede volver a activarse mañana. Calcule primero la utilidad futura bajo la política restringida. Para incorporar incertidumbre consulte las [trayectorias con choques comunes](dsge_paths.md).
