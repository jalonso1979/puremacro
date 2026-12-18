> 🇬🇧 [English](../dp_ha.md) · 🇪🇸 Español

# 7. Una recesión con riesgo de ingresos sin seguro

[Descargar el cuaderno](tutorials/dp_ha.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

La productividad cae durante tres periodos. Cuando vuelve a su nivel habitual, ¿se recuperan de inmediato el salario y el consumo? Resolveremos conjuntamente los precios y la distribución de la riqueza. Después eliminaremos la producción para estudiar quién presta cuando los hogares solo pueden endeudarse entre sí.

Ejecute los bloques de Python en orden. PureMacro incluye los tres archivos. El capítulo de [consumo y ahorro](course_consumption.md) estudia el problema del hogar a precios dados.

## 1. Leer las ecuaciones

```python
from importlib.resources import files

import numpy as np
from puremacro import dp

examples = files("puremacro.dp").joinpath("_examples")
source = examples.joinpath("aiyagari.mod").read_text()
print(source)
model = dp.load_ha(source)
print(model.explain())
print(model.efficiency.round(4))
print(model.P.round(4))
```

El hogar observa sus activos \(a\) y el logaritmo de su eficiencia \(z\) antes de elegir los activos de mañana \(a'\). Cada fila de `P` contiene las probabilidades de las perturbaciones del periodo siguiente. El hogar no puede asegurarse contra esa incertidumbre. El archivo declara el presupuesto y la utilidad mediante `c = (1+r)*a + w*exp(z) - a(+1)` y `maximize crra(c,gamma)`. La ecuación de Bellman es

\[
V_t(a,z)=\max_{a'\geq \underline a}
\left\{u((1+r_t)a+w_t e^z-a')+\beta\sum_{z'}P_{zz'}V_{t+1}(a',z')\right\}.
\]

El consumo debe ser positivo. El primer punto de la malla determina el límite de endeudamiento, aquí cero. La elección `a(+1)` es continua. El método de la malla endógena (EGM) interpola entre los nodos de activos. La malla cuadrática concentra puntos cerca del límite de crédito.

El bloque `firm` especifica \(Y_t=A_tK_t^\alpha L_t^{1-\alpha}\), con tasa neta \(r_t=\alpha Y_t/K_t-\delta\) y salario \(w_t=(1-\alpha)Y_t/L_t\). El bloque `equilibrium` impone

\[
K_t=\sum_{a,z}a\,\mu_t(a,z),\qquad L_t=\sum_{a,z}e^z\mu_t(a,z).
\]

El capital corresponde a los activos al inicio del periodo. El ahorro de hoy financia el capital del **siguiente** periodo. La distribución estacionaria de la eficiencia implica \(L=1.05659\). Suponer que el trabajo es igual a uno cambiaría el equilibrio.

## 2. Resolver el equilibrio estacionario

```python
ss = model.steady_state()
print(ss.summary())
print("K, L, Y, C", np.round([ss.K, ss.L, ss.Y, ss.C], 5))
print("Errores de distribución y Euler", ss.stationarity_error, ss.euler_mean)
a = model.assets
np.testing.assert_allclose(ss.K, np.sum(ss.distribution*a[:, None]), atol=1e-10)
np.testing.assert_allclose(ss.Y, ss.C + model.delta*ss.K, atol=1e-9)
```

Para cada tasa tentativa las empresas demandan \(L[\alpha A/(r+\delta)]^{1/(1-\alpha)}\) unidades de capital. EGM determina la regla de ahorro. Una elección entre dos nodos reparte la probabilidad entre ambos de manera que preserve el ahorro medio. El algoritmo calcula la distribución invariante de esta cadena conjunta de activos e ingresos. El método de Brent encuentra una tasa que iguala los activos de los hogares con la demanda de capital.

La tasa neta estacionaria ronda el **5.36% por periodo** y el capital es **4.97265**. Aproximadamente el **2.69%** elige el límite de endeudamiento. Es un ejemplo sin calibración para un país ni una frecuencia concretos.

## 3. Anunciar una perturbación transitoria

Los hogares conocen toda la trayectoria de productividad antes de decidir en la fecha 0. Los activos iniciales están predeterminados. La productividad vale 0.95, 0.97 y 0.99 en las fechas 0, 1 y 2, y después vuelve a 1.

```python
cut = model.solve()
p = cut.path
print(cut.summary())
print(p.loc[:5, ["productivity", "r", "w", "K", "K_next", "C", "constrained_share"]].round(5))
print("Fechas de consumo y capital mínimos", p.C.idxmin(), p.K.idxmin())
print("Dimensiones", cut.savings.shape, cut.distributions.shape)
```

Dada una trayectoria tentativa de tasas, el algoritmo resuelve hacia atrás desde la regla de consumo terminal. La ecuación de Euler de una elección interior utiliza la tasa **del periodo siguiente**,

\[
c_t^{-\gamma}=\beta(1+r_{t+1})\sum_{z'}P_{zz'}c_{t+1}(a',z')^{-\gamma}.
\]

En el límite de crédito el lado izquierdo puede superar al derecho. Después el algoritmo propaga la distribución inicial hacia delante mediante las reglas de ahorro. El método de Broyden ajusta conjuntamente las tasas para que \(K_t-K_t^d\) tienda a cero. Así se resuelven las ecuaciones no lineales a lo largo de la trayectoria anunciada.

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
for ax, pairs in zip(axes, [
    [("productivity", 1., "Productividad"), ("w", ss.w, "Salario")],
    [("C", ss.C, "Consumo"), ("K", ss.K, "Capital")],
]):
    for name, baseline, label in pairs:
        series = 100*(p[name].iloc[:25]/baseline - 1)
        ax.plot(series.index, series, lw=2, label=label)
    ax.axhline(0, lw=.7, color="0.4")
    ax.axvline(3, lw=1, color="0.5", linestyle="--")
    ax.set(xlabel="Fecha", ylabel="Variación respecto al equilibrio inicial (%)")
    ax.legend(frameon=False)
plt.show()
```

El consumo toca fondo en la fecha 1 con 1.42782. En la fecha 3 la productividad ya se ha recuperado y el capital alcanza su **mínimo** de 4.85354. El menor ahorro de las fechas precedentes deja menos capital por trabajador. El salario sigue en 1.10804 frente al 1.11775 inicial. La tasa neta ya supera su nivel estacionario anterior.

## 4. Revisar tres fuentes de error

```python
mu = cut.distributions
np.testing.assert_allclose(mu.sum(axis=(1, 2)), 1., atol=1e-10, rtol=0)
np.testing.assert_allclose((mu[:-1]*cut.savings).sum(axis=(1, 2)), p.K_next, atol=1e-10, rtol=0)
np.testing.assert_allclose(p.Y + (1-model.delta)*p.K, p.C + p.K_next, atol=1e-9, rtol=0)
assert cut.residual <= model.tol and cut.tail_error <= model.tail_tol
print("Mercado, máximo de Euler, terminal", cut.residual, p.euler_max.max(), cut.tail_error)

flat = dp.solve_ha(source, params={"impact": 1.})
np.testing.assert_allclose(flat.path.C, ss.C, rtol=0, atol=1e-9)
longer = dp.solve_ha(source, params={"T": 180})
refined = dp.load_ha(source, params={"nodes": 480}).steady_state()
print("Comprobación terminal con 180 fechas", longer.tail_error)
print("Tasa y máximo de Euler con 480 nodos", refined.r, refined.euler_max)
```

- **Equilibrio de mercado.** `residual` es la mayor brecha absoluta entre oferta y demanda de capital para las fechas 0 a \(T-1\), aquí inferior a \(10^{-7}\). La identidad de recursos y la conservación de la masa se verifican por separado.
- **Aproximación del hogar.** `euler_max` mide el mayor error relativo absoluto de Euler. En el límite de crédito solo cuenta las violaciones de la desigualdad. `euler_mean` pondera esos errores por población. Duplicar los nodos de activos reduce el máximo estacionario de aproximadamente \(3.01\times10^{-5}\) a \(8.85\times10^{-6}\). La tasa pasa de 0.053594 a 0.053652 aunque el mercado esté en equilibrio con alta precisión en ambas mallas.
- **Truncamiento temporal.** La última distribución es \(\mu_T\). `tail_error` toma el mayor valor entre \(|K_T-K^*|\) y la distancia de variación total \(\tfrac12\sum|\mu_T-\mu^*|\). Los asteriscos denotan el estado estacionario terminal. Aumentar el horizonte de 120 a 180 reduce el indicador de aproximadamente \(7.1\times10^{-5}\) a \(1.2\times10^{-5}\). La trayectoria finita aproxima la convergencia al equilibrio terminal.

## 5. Ejercicios resueltos

**Una perturbación permanente.** Sustituya la caída de tres periodos por una pérdida permanente de productividad del 3%. Antes de ejecutar la celda siguiente, decida si el capital puede saltar en la fecha 0.

```python
stationary_text = source.split("transition;")[0]
permanent = dp.solve_ha(stationary_text + "transition(periods=160, terminal_productivity=.97);")
print("Capital inicial y nuevo capital estacionario", permanent.path.K.iloc[0], permanent.terminal.K)
np.testing.assert_allclose(permanent.path.K.iloc[0], ss.K)
print("Discrepancia terminal", permanent.tail_error)
```

La distribución inicial fija el capital en 4.97265. El nuevo capital estacionario es aproximadamente 4.74170. Al indicar únicamente `terminal_productivity` se aplica ese nivel desde la fecha 0 y se resuelven sus precios estacionarios y su regla de ahorro.

**Menos crédito en la economía de Huggett.** Elimine la empresa. Los hogares reciben dotaciones \(e^z\) y negocian bonos de oferta neta nula. Prediga el cambio en la tasa si la deuda máxima baja de 1 a 0.5.

```python
exchange = examples.joinpath("huggett.mod").read_text()
print(exchange)
for debt in (1., .5):
    bonds = dp.solve_ha(exchange, params={"debt": debt})
    print(debt, f"{bonds.r:.3%}", f"{bonds.constrained_share:.2%}")
    assert abs(bonds.K) < 1e-9 and abs(bonds.C-bonds.Y) < 1e-9
```

La tasa neta cae de **2.258% a −0.142%**. Con menos margen para endeudarse, los hogares desean en conjunto más activos al precio anterior. La tasa baja hasta que las posiciones netas deseadas vuelven a sumar cero. La proporción de hogares en el límite pasa de 11.59% a 17.84%. En esta economía de intercambio `K` indica los bonos medios, `Y` la dotación media y `w=1` la normalización del precio.

## 6. ¿Qué pasa con un préstamo firmado antes de la recesión?

Aplique la misma perturbación de tres periodos a las dotaciones. Un hogar llega con activos \(a_t\) y recibe la tasa **pactada antes** \(r_t\). En la fecha 0 esa tasa es la del equilibrio inicial. La noticia afecta la tasa de un **nuevo** préstamo \(r_{t+1}\), pagadera en el periodo siguiente. Una unidad de \(a_{t+1}\) cuesta una unidad de consumo actual.

\[
c_t+a_{t+1}=(1+r_t)a_t+E_t e^{z_t},
\qquad B_{t+1}=\sum_{a,z}\mu_t(a,z)a_{t+1}(a,z)=0.
\]

El factor \(E_t\) multiplica la dotación de cada hogar. Los préstamos redistribuyen consumo entre hogares. En esta economía cerrada sin almacenamiento, el crédito interno no permite trasladar la dotación agregada de una fecha a otra. Al sumar los presupuestos se obtiene \(C_t=E_t L\) si las posiciones netas heredadas y las nuevas suman cero.

```python
bond_file = examples.joinpath("huggett_transition.mod")
print(bond_file.read_text())
economy = dp.load_ha(bond_file)
fall = economy.solve()
q = fall.path
print(fall.summary())
print(q.loc[:4, ["endowment", "r", "r_next", "C", "lending", "borrowing"]].round(6))
np.testing.assert_allclose(q.r.iloc[1:], q.r_next.iloc[:-1])
np.testing.assert_allclose(q.C, q.endowment*fall.initial.L, rtol=0, atol=economy.tol)
np.testing.assert_allclose(q.lending, q.borrowing, rtol=0, atol=economy.tol)
```

En la fecha 0 la tasa heredada es 2.258%. El préstamo nuevo paga 7.358% en el periodo siguiente. Los hogares quisieran endeudarse anticipando la recuperación. La tasa aumenta hasta que los prestamistas ofrecen el mismo crédito que demandan los deudores, unas 0.436 unidades por hogar. La cota estacionaria \(1/\beta-1\) limita la tasa de largo plazo. Una tasa transitoria puede superarla.

### Verifique el equilibrio con las decisiones de los hogares

El algoritmo no lineal ajusta las \(T\) tasas nuevas. En cada intento recalcula las políticas hacia atrás y propaga la distribución conjunta hacia adelante. En la fecha \(T\) respeta el último contrato y usa la continuación estacionaria a partir de \(T+1\). Para comprobarlo, recupere las cantidades sin recurrir a las columnas agregadas del informe.

```python
grid = fall.asset_grids
weights = fall.distributions
issued = (weights[:-1]*fall.savings).sum(axis=(1, 2))
inherited = (weights*grid[:, :, None]).sum(axis=(1, 2))
np.testing.assert_allclose(issued, inherited[1:], atol=1e-11, rtol=0)
np.testing.assert_allclose(issued, 0., atol=economy.tol, rtol=0)
np.testing.assert_allclose(weights.sum(axis=(1, 2)), 1., atol=1e-11, rtol=0)
assert np.all(fall.savings.max(axis=(1, 2)) < grid[1:, -1])
print(grid[:7, -1].round(3), q.euler_max.max(), fall.tail_error)
```

¿Por qué consultar `asset_grids`? La subida de tasas puede llevar a un hogar rico en activos por encima del nodo superior original de 40. El algoritmo amplía la parte alta de la malla en las fechas afectadas, hasta unas 41.63 unidades en este caso. Luego vuelve a resolver y comprueba toda la política. El límite de deuda permanece fijo. Use la fila \(t\) de la malla para los activos actuales y la fila \(t+1\) para el destino del ahorro. La malla terminal recupera las coordenadas originales.

### Ejercicio — cambie la duración del choque

Compare la caída transitoria, una caída permanente de la misma magnitud y un aumento transitorio. ¿Qué trayectorias tienen el mismo consumo al impacto? ¿Coincidirán las tasas de los bonos nuevos?

```python
lasting = dp.solve_ha(exchange + "transition(periods=80, terminal_endowment=.95);")
rise = dp.solve_ha(bond_file, params={"impact": 1.05})
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
for result, name in [(fall, "Caída transitoria"),
                     (lasting, "Caída permanente"),
                     (rise, "Aumento transitorio")]:
    x = result.path.iloc[:12]
    axes[0].plot(x.index, x.C, "o-", label=name)
    axes[1].plot(x.index, 100*x.r_next, "o-", label=name)
axes[0].set(xlabel="Fecha", ylabel="Consumo medio")
axes[1].set(xlabel="Fecha de emisión", ylabel="Tasa del préstamo nuevo (%)")
axes[1].axhline(100*fall.initial.r, color=".4", ls="--")
axes[0].legend(frameon=False, fontsize=9)
plt.show()

for result in (fall, lasting, rise):
    print(result.path.C.iloc[0], result.path.r_next.iloc[0], result.terminal.r)
```

Ambas caídas dan un consumo de 1.00376 al impacto. La pérdida permanente no trae consigo una recuperación contra la cual endeudarse. La nueva tasa apenas alcanza 2.382% y converge a cerca de 2.407%. El aumento transitorio genera una tasa de −2.467%. Las dos respuestas transitorias difieren en magnitud absoluta con respecto a 2.258%.

```python
for change in ({"T": 120}, {"nodes": 400}):
    other = dp.solve_ha(bond_file, params=change)
    print(change, abs(other.path.r_next[:20]-q.r_next[:20]).max(),
          other.path.euler_max.max())
```

Las primeras 20 tasas nuevas cambian menos de 0.000001 al usar 120 fechas y menos de un punto base al usar 400 nodos de activos. La malla más fina reduce el mayor error de Euler de aproximadamente 0.000043 a 0.000014. Estas comparaciones evalúan esta calibración y este choque.

## Alcance y diagnóstico

- `load_ha` acepta rutas o texto y valida una familia simbólica concreta. Siga las formas de las ecuaciones impresas arriba, incluida la misma participación del capital en las tres ecuaciones de la empresa. Utilice `log(c)` o `crra(c,gamma)`, `grid(lo,hi,n)` para una malla lineal o un vector numérico, y `markov`, `tauchen` o `rouwenhorst` para una cadena de ingresos irreducible. Para niveles positivos use `z` en el ingreso laboral y el agregado de trabajo. Para logaritmos use `exp(z)` en ambos. Omitir el coeficiente de productividad en la producción equivale a \(A=1\).
- Si se omite `transition` se resuelve solo el estado estacionario. Una productividad escalar rige hasta la fecha \(T-1\). Un vector indica niveles desde la fecha 0 y completa el resto con `terminal_productivity`, por defecto el nivel original. El bloque de transición y el comando equivalente `transition(...)` admiten `periods`, `productivity`, `terminal_productivity` y `tail_tol`. En intercambio use `endowment` y `terminal_endowment` en lugar de los campos de productividad. Se requiere al menos uno. El presupuesto acepta `E*exp(z)`, `E*z` o una escala unitaria por omisión. Se mantienen las mismas convenciones para escalares, vectores y valores terminales.
- `solve(method=egm)` acepta `bracket=[lo,hi]` para la tasa estacionaria, `tol` para el equilibrio, `max_iter` para los algoritmos de precios, `egm_tol` y `egm_max_iter` para la iteración estacionaria de consumo y `euler_tol` para las violaciones relativas de Euler. El intervalo debe contener un cambio de signo del exceso de oferta y satisfacer \(-\delta<r<1/\beta-1\) con producción o \(-1<r<1/\beta-1\) con intercambio. Las tasas transitorias pueden superar el límite estacionario.
- En intercambio `tail_error` incluye el valor absoluto de la diferencia entre la última tasa pactada y la estacionaria, la brecha de posiciones netas y la distancia de variación total. Para evaluar la última ecuación de Euler use `continuation_consumption` en la fecha terminal.
- Si el ahorro alcanza el último nodo, aumente `amax` y `nodes` a la vez, aunque haya poca masa en ese nodo. Si la discrepancia terminal es excesiva, aumente `T`. El algoritmo comprueba que la cadena conjunta tenga una única clase recurrente. No demuestra la unicidad del equilibrio ni incorpora perturbaciones agregadas futuras imprevistas.
