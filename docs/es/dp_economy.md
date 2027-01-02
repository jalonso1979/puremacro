> 🇬🇧 [English](../dp_economy.md) · 🇪🇸 Español

# 13. ¿Quién gana cuando el impuesto a la nómina financia una transferencia uniforme?

[Descargar el cuaderno](tutorials/dp_economy.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

[Explore 21 reformas fiscales](../assets/redistribution.html#es)

En la economía inicial cada trabajador paga el 5% de sus ingresos laborales y recibe la misma transferencia por persona. En la fecha 0 el gobierno anuncia que la tasa será de 8% en la fecha 1 y de 12% desde la fecha 2. Hoy nadie paga más. ¿Cambia el consumo de inmediato? ¿Quién valora el nuevo seguro lo suficiente para aceptar una reducción del capital de largo plazo?

## Del ahorro a dos mercados

Los hogares tienen las preferencias y el riesgo laboral del [capítulo 7](dp_ha.md). La oferta laboral es fija. La eficiencia es \(e^z\) y \(z\) sigue una cadena de Markov de tres estados. El ahorro en capital es el único medio de trasladar riqueza entre fechas. Sea \(D_t\) la transferencia común. Dados los precios, cada hogar resuelve

\[
V_t(a,z)=\max_{a'\ge0}\left\{u(c)+\beta\sum_{z'}P_{zz'}V_{t+1}(a',z')\right\},
\quad c=(1+r_t)a+(1-\tau_t)w_t e^z+D_t-a'.
\]

Hay dos incógnitas por fecha. El capital inicial \(K_t\) determina los precios mediante los productos marginales de la empresa. La transferencia determina el ingreso disponible. Ambos deben ser compatibles con la distribución \(\mu_t\) de activos y eficiencia.

\[
K_t=\int a\,d\mu_t,\qquad D_t=\int\tau_t w_t e^z\,d\mu_t.
\]

```python
from importlib.resources import files
import matplotlib.pyplot as plt
import numpy as np
import puremacro as pm
from puremacro import dp

source = files("puremacro.dp").joinpath("_examples/redistribution.mod")
text = source.read_text()
print(text)
economy = pm.load(source)
print(economy.spec.explain())
```

| Bloque | Interpretación de las declaraciones |
|---|---|
| `inputs` | Estos niveles pueden variar por fecha. La malla, las preferencias y la ley de los choques son fijas. |
| `unknowns` | Valores iniciales para el cálculo. Deben implicar ingresos viables y una tasa estacionaria con `beta*(1+r)<1`. |
| `model` | Defina precios en orden. `mean(exp(z))` usa las probabilidades invariantes de la cadena exógena. |
| `household` | Defina el ingreso laboral disponible por estado. El hogar admite un activo, un rendimiento neto común, utilidad CRRA o logarítmica y trabajo fijo. |
| `aggregates` | Cada lado derecho se integra sobre la distribución conjunta actual. `a` es la riqueza heredada y `a(+1)` el ahorro elegido hoy. |
| `equilibrium` | Escriba una igualdad por incógnita. Para `K=assets` el residuo con signo es `K-assets`. |
| `checks` | Escriba identidades independientes como expresiones que deben anularse. Una falla genera un error incluso si la iteración convergió. |
| `transition`, `terminal` | Un vector corto empieza en la fecha 0. El nivel terminal completa las fechas restantes. Un escalar rige durante toda la transición. Sin nivel terminal explícito se vuelve al valor inicial. |

Escriba la verificación fiscal como `treasury=tau*w*L-rebate;`. La diferencia mide la recaudación sin gastar en unidades del bien. Un valor positivo indica que el gobierno retuvo parte del impuesto. El bloque `checks` rechaza comparaciones como `treasury=tau*w*L==rebate;` porque una comparación falsa podría contarse como un error de cero. En `aggregates` sí puede usar indicadores como `low_share=z<0;` para medir proporciones de la población.

## Verifique la cronología y la regla fiscal

PureMacro resuelve ambos estados estacionarios con pasos amortiguados de Newton. Para cada trayectoria tentativa de capital y transferencias resuelve las decisiones de atrás hacia delante y propaga la población hacia el futuro usando los dos nodos de activos vecinos. Broyden actualiza la trayectoria completa de incógnitas. Hay previsión perfecta después del anuncio. El riesgo individual persiste.

```python
x = economy.solve()
p = x.path
print(x.summary())
print(x.initial.levels[["K", "C", "r", "w"]])
print(x.terminal.levels[["K", "C", "r", "w"]])
print(x.markets.abs().max(), x.checks.abs().max())

mu = x.distributions
capital = mu.sum(axis=2) @ economy.spec.assets
np.testing.assert_allclose(capital[:-1], p.K, atol=1e-8, rtol=0)
np.testing.assert_allclose(capital[1:], p.next_assets, atol=1e-10, rtol=0)
np.testing.assert_allclose(p.rebate, .64 * p.tau * p.Y, atol=1e-8, rtol=0)
np.testing.assert_allclose(mu.sum(axis=(1, 2)), 1., atol=1e-11, rtol=0)
assert p.market_residual.max() < 1e-8 and p.check_residual.max() < 1e-8
```

Las 160 fechas implican 161 distribuciones. La última se hereda en la economía terminal. Con esta calibración, al anunciarse la reforma el consumo pasa de 1.44444 a 1.44916 mientras el capital sigue en 4.91590. El capital estacionario termina en 4.84287. Las transferencias reducen la exposición al riesgo laboral y el incentivo al ahorro precautorio.

```python
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained")
for col, label in [("K","Capital"), ("C","Consumo")]:
    ax[0].plot(100*(p[col]/x.initial.levels[col]-1), label=label)
ax[0].axhline(0, color="#777", lw=.8)
ax[0].legend()
ax[0].set(xlabel="Fecha", ylabel="Cambio respecto al inicio (%)")
a = economy.spec.assets
for j, z in enumerate(economy.spec.efficiency):
    ax[1].plot(a[a <= 20], x.cev_percent[a <= 20,j], label=f"z = {z:.2f}")
ax[1].axhline(0, color="#777", lw=.8)
ax[1].legend()
ax[1].set(xlabel="Activos heredados", ylabel="Equivalente de consumo (%)")
plt.show()
```

## Compruebe el bienestar en la dirección opuesta

`cev_percent` calcula el aumento porcentual permanente del consumo base que da a cada hogar inicial la misma utilidad que la reforma. `welfare_percent` hace la comparación antes de observar el estado inicial. Promediar porcentajes individuales puede dar una respuesta distinta. Para \(\gamma=2\), la utilidad es \(1-1/c\). Recupere el mismo cambio integrando la utilidad del consumo hacia delante e incluyendo el valor de la población terminal.

```python
beta = economy.spec.beta
flow = ((1 - 1/x.consumption) * mu[:-1]).sum(axis=(1, 2))
new = beta**np.arange(len(p)) @ flow + beta**len(p) * np.sum(mu[-1] * x.terminal.value)
old = np.sum(mu[0] * (1 - 1/x.initial.consumption)) / (1-beta)
gain = 100 * ((1 - (1-beta)*old)/(1 - (1-beta)*new) - 1)
np.testing.assert_allclose(gain, x.welfare_percent, atol=1e-9, rtol=0)
print(gain, x.welfare_shares())
print((mu[0]*x.cev_percent).sum(axis=0)/mu[0].sum(axis=0))
```

Las tres fracciones de `welfare_shares()` ponderan a los hogares por su masa **inicial**. Por defecto, los cambios superiores a +0.0001% del consumo base cuentan como ganancias y los inferiores a −0.0001% como pérdidas. Ambos extremos y todo el intervalo quedan sin clasificar. `winner_share`, `loser_share` y `unresolved_share` usan la misma convención. `welfare_shares(threshold_percent=0.01)` amplía la banda a ±0.01%. Al cambiar el umbral se conservan las políticas y el bienestar calculados.

El equivalente agregado es cercano a +0.486%. Alrededor del 85% de los hogares iniciales gana. Las ganancias individuales medias en los tres estados de ingreso son +0.958%, +0.405% y −0.003%. La tercera estimación está muy cerca de cero. Pruebe la malla antes de sacar conclusiones sobre ese grupo.

## Ejercicio — ¿qué pasa si el gobierno devuelve a cada trabajador su propio pago?

Conserve el presupuesto del gobierno y cambie la incidencia. Una transferencia proporcional a la eficiencia, \(D_t e^z/L\), compensa exactamente el impuesto. Prediga el consumo y el bienestar y luego cambie una ecuación en memoria.

```python
proportional = text.replace("+rebate;", "+rebate*exp(z)/L;")
neutral = dp.solve_economy(proportional, params={"T": 10})
print(neutral.welfare_percent, neutral.path.rebate.iloc[[0, -1]])
assert neutral.path.rebate.iloc[-1] > 2 * neutral.path.rebate.iloc[0]
assert abs(neutral.welfare_percent) < 1e-7
```

Repita el caso neutral con una tolerancia de mercado más laxa. Con una banda demasiado estrecha, los errores numéricos pueden hacer que un impuesto neutral parezca redistributivo. La tolerancia de mercado usa las unidades de cada residuo. El umbral de bienestar se expresa como porcentaje del consumo. **El umbral no acota el error numérico.** Antes de interpretar cambios pequeños, compare los valores de cada hogar con una solución de mayor precisión.

```python
loose = dp.solve_economy(proportional.replace("tol=1e-8", "tol=1e-5"), params={"T": 10})
for run in (loose, neutral):
    print(abs(run.cev_percent).max(), run.welfare_shares(threshold_percent=1e-8))
    print(run.welfare_shares())
    assert np.isclose(run.unresolved_share, 1.0)
print(abs(loose.cev_percent - neutral.cev_percent).max())
```

La transferencia media supera el doble aunque el presupuesto del hogar queda igual. Esta prueba aísla la redistribución. Ahora verifique el resultado original con una malla más fina y un horizonte más largo. Después elimine el impuesto y reproduzca el algoritmo de producción del capítulo 7.

```python
fine = pm.load(source, params={"nodes": 480, "T": 220}).solve()
print(fine.welfare_percent, fine.winner_share, fine.terminal_asset_gap)
print((fine.distributions[0] * fine.cev_percent).sum(axis=0) / fine.distributions[0].sum(axis=0))
benchmark = pm.load(source, params={"initial_tax": 0}).transition(
    periods=120, paths={"A": [.95, .97, .99]})
other = pm.load(source.with_name("aiyagari.mod")).solve()
for col in ["K", "C", "Y", "r", "w"]:
    np.testing.assert_allclose(benchmark.path[col], other.path[col], atol=1e-7, rtol=0)
```

La malla fina da cerca de +0.4844% y un 84.36% de beneficiados. Cambiaron tanto la malla como el horizonte. Varíe cada uno por separado para atribuir la diferencia. Diez periodos bastan para la reforma neutral, pero fallan la prueba terminal de la reforma original. Ni este ejemplo ni su control interactivo identifican un impuesto óptimo para una economía real. El trabajo es fijo, el presupuesto se equilibra cada periodo y el proceso de choques individuales es invariante.

## ¿Qué ocurre si el impuesto se ajusta gradualmente?

Suponga que el gobierno anuncia una meta de 12% y cierra la mitad de la
brecha cada periodo. En la versión de desarrollo declare `target` en
`inputs`, pase `tau` a `unknowns` y agregue la ecuación de ajuste. El archivo
incluido también define la persistencia, el anuncio y ambos extremos.

```text
equilibrium;
    K=assets;
    rebate=revenue;
    tau=(1-persistence)*target+persistence*tau(-1);
end;
```

```python
rule = files("puremacro.dp").joinpath("_examples/smoothed_tax.mod")
reform = pm.load(rule).solve()
print(reform.path[["target", "tau", "K", "C", "rebate"]].head())
np.testing.assert_allclose(reform.path.tau.iloc[:3], [.085, .1025, .11125], atol=1e-8)
assert reform.markets.abs().max().max() < 1e-8
assert reform.checks.abs().max().max() < 1e-8

local = pm.load(rule, params={"T": 6, "reform_tax": .05})
change = local.jacobian(inputs=["target"], outputs=["tau", "C"],
                        dates=[0, 3], verify=True).require()
print(change.jacobian)
```

Partiendo de 5%, la tasa llega a 8.5% al impacto y a 10.25% un periodo
después. El segundo ejercicio aísla cambios pequeños y temporales alrededor
de una meta constante de 5%. Un cambio anunciado para la fecha 3 deja fijo
el impuesto de hoy, pero los hogares ya modifican su consumo. La columna de
la fecha 3 muestra el efecto del anuncio. La derivada del impuesto es 0.5
en la fecha 3 y 0.25 en la fecha 4.

En un archivo `dp.Economy` de un activo, las entradas y las incógnitas
admiten `(-1)` y `(+1)` en `model`, ambos lados de las ecuaciones de
equilibrio y `checks`. Un rezago anterior al inicio usa el estado estacionario
inicial. Un adelanto posterior a la última fecha usa el estado estacionario
terminal. En equilibrio estacionario ambos toman los niveles corrientes.
Los agregados derivados y las políticas de los hogares tienen sus propias
reglas temporales. En particular, `a(+1)` en `aggregates` es el ahorro de hoy.

Los bloques de hogares y mercados son extensiones de PureMacro. Use
`pm.load` para leerlos. Con un archivo ordinario de Dynare pruebe las
[derivadas del estado estacionario](equilibrium_linearization.md).

## ¿Cuánto capital desplaza la deuda pública?

Suponga que los hogares también pueden comprar bonos del gobierno. Ambos
activos pagan la misma tasa, de modo que el hogar sigue eligiendo un solo
nivel de ahorro. El gobierno refinancia un saldo fijo `B` y paga los
intereses antes de repartir la recaudación restante. Los activos de los
hogares incluyen ambos títulos. ¿Qué parte de una unidad adicional de
deuda pública provendría de un aumento del ahorro?

```text
equilibrium;
    [name='government budget'] rebate + r*B = revenue;
    [name='tax rule'] tau - persistence*tau(-1) = (1-persistence)*target;
    [name='capital'] assets = K + B;
end;
```

Escriba ambos lados de cada ecuación. Los nombres entre corchetes son
opcionales. La [sintaxis de Dynare para etiquetar ecuaciones](https://www.dynare.org/manual/the-model-file.html)
también usa `name`. Aquí el bloque `equilibrium` es propio de PureMacro.
El archivo fija `B=0` para recuperar el ejercicio anterior como caso particular.

```python
debt_file = files("puremacro.dp").joinpath("_examples/implicit_tax.mod")
B = .15
debt = pm.load(debt_file, params={"B": B})
print(debt.structure()[["name", "line", "equation", "sign"]])
print(debt.diagnose().summary())
experiment = debt.solve()
s = experiment.path
stock = experiment.distributions.sum(axis=2) @ debt.spec.assets
np.testing.assert_allclose(stock[:-1], s.K + B, rtol=0, atol=1e-8)
np.testing.assert_allclose(s.rebate + s.r*B, s.tau*s.w*s.L, rtol=0, atol=1e-8)
np.testing.assert_allclose(s.Y + .92*s.K, s.C + stock[1:] - B, rtol=0, atol=1e-8)
print(experiment.initial.levels[["assets", "K", "r", "rebate"]])

effect = debt.jacobian(parameters=["B"], outputs=["assets", "K", "C", "r"],
                       verify=True).require()
slope = effect.jacobian["B"]
np.testing.assert_allclose(slope.assets - slope.K, 1., rtol=0, atol=1e-7)
print(slope)
```

Con `B=.15`, los activos iniciales son aproximadamente 5.055 y el capital
físico es 4.905. El último cálculo compara **economías estacionarias**
cerca de ese nivel de deuda. En la malla de 240 nodos, por unidad adicional
de deuda los activos aumentan alrededor de 0.928 y el capital disminuye 0.072.
El momento de la emisión depende de la regla fiscal que determina las
transferencias y el pago de intereses.

`structure()` asigna una incógnita distinta a cada ecuación mediante las
dependencias que pasan por los precios y las decisiones de los hogares.
`direct` enumera las incógnitas escritas en la ecuación. `dependencies`
incluye también los efectos indirectos. El residuo es la diferencia entre
el lado izquierdo y el derecho multiplicada por `sign`. El ajuste de escala
durante el cálculo conserva esas unidades en los resultados.

Pruebe a eliminar la ecuación presupuestaria y luego a duplicarla. El lector
localiza las ecuaciones faltantes o redundantes antes de resolver. Una
asignación completa sólo comprueba la estructura. La dependencia numérica
a los precios tentativos aún puede impedir la solución. Conserve el
equilibrio de bienes como verificación independiente.

## ¿Quién paga una transferencia financiada con deuda?

Mantenga el impuesto a la nómina en 5%. En la fecha 0 el gobierno anuncia
una transferencia extraordinaria de 0.025 por persona para la fecha 1.
¿Puede cambiar el consumo antes de que el gobierno emita bonos?

En `dynamic_debt.mod`, `B` es el saldo de la deuda **al cierre** de cada
periodo. Los hogares comienzan con `opening=B(-1)`. Denote por \(b_t\) la
meta de deuda, por \(s_t\) la transferencia extraordinaria y por \(R_t\)
la recaudación del impuesto a la nómina. El gobierno fija la transferencia
total \(D_t\) y emite la deuda necesaria para cubrir su presupuesto.

\[
D_t=R_t-r_t b_t+s_t-0.4(B_{t-1}-b_t),\qquad
B_t+R_t=(1+r_t)B_{t-1}+D_t.
\]

Cuando la deuda supera la meta, bajan las transferencias futuras. Los
intereses sobre el excedente dependen del rendimiento del capital. El bloque
`stocks` vincula `B` con la variable exógena `debt_target`. Cada solución
estacionaria debe alcanzar su meta con tolerancia `tol`. Aquí ambas metas
son 0.20. El último saldo al cierre debe quedar a una distancia máxima de
`tail_tol` de su valor estacionario final. El modelo también verifica la
distribución de los hogares.

```python
debt_path = files("puremacro.dp").joinpath("_examples/dynamic_debt.mod")
fiscal = pm.load(debt_path)
issue = fiscal.solve()
d = issue.path
wealth = issue.distributions.sum(axis=2) @ fiscal.spec.assets
opening = np.r_[issue.initial.levels.B, d.B.iloc[:-1]]
np.testing.assert_allclose(wealth[:-1], d.K + opening, rtol=0, atol=1e-8)
np.testing.assert_allclose(d.issuance, d.r*opening - d.primary_surplus, rtol=0, atol=1e-8)
np.testing.assert_allclose(d.Y + .92*d.K, d.C + wealth[1:] - d.B, rtol=0, atol=1e-8)
cols = ["opening", "B", "issuance", "primary_surplus", "K", "C"]
print(issue.initial.levels[["K", "C"]])
print(d[cols].head())
longer = pm.load(debt_path, params={"T": 180}).solve()
np.testing.assert_allclose(d[cols].iloc[:40], longer.path[cols].iloc[:40], rtol=0, atol=1e-8)
```

En la malla de 160 nodos, el consumo pasa de 1.443852 a 1.443973 al
anunciarse la medida. La deuda se mantiene en 0.20 ese periodo, sube a
0.225 cuando se paga la transferencia y baja a cerca de 0.21637 al periodo
siguiente. El código compara las primeras 40 fechas con horizontes de 120
y 180 periodos. Pruebe `terminal_debt=.23` y `shock=0` juntos. ¿Cuánto pide
prestado el gobierno de inmediato si los hogares heredan el mismo saldo
inicial pero la meta aumenta de forma permanente?

## ¿Cómo cambia la respuesta con la fecha del anuncio?

En la meta estacionaria, el cambio marginal de la tasa multiplica una
brecha de deuda igual a cero. El efecto de primer orden de una unidad de
transferencia sobre la deuda es 1 en la fecha del pago. Después decae por
un factor de `1+r−0.4` por periodo. El consumo puede reaccionar antes del pago.

```python
import pandas as pd

fields = ["K", "B", "C", "r", "primary_surplus"]
linear = fiscal.sequence_jacobian(periods=40, inputs=["stimulus"], outputs=fields)
pulse = pd.DataFrame({"stimulus": [1e-4]}, index=[1])
predicted = linear.response(pulse)
nonlinear = fiscal.transition(periods=40, paths={"stimulus": [0., 1e-4]})
actual = nonlinear.path[fields] - nonlinear.initial.levels[fields]
np.testing.assert_allclose(predicted, actual, atol=3e-9, rtol=0)
decay = 1 + nonlinear.initial.levels.r - .4
np.testing.assert_allclose(predicted.B / 1e-4, np.r_[0., decay**np.arange(39)],
                           atol=1e-8, rtol=0)
print(predicted.head())
```

`sequence_jacobian` calcula todas las fechas de intervención alrededor del
**estado estacionario inicial**, con ambos extremos fijos en ese punto.
Deja de lado la reforma anunciada en el archivo y el cambio terminal. El
cálculo de los hogares sigue el
[algoritmo de noticias de Auclert y coautores](https://web.stanford.edu/~aauclert/sequence_space_jacobian_november2020.pdf).
Ante un cambio de precios, el método separa el efecto inmediato sobre las
decisiones del cambio en la distribución siguiente. Propaga este último
mediante los resultados futuros esperados. El equilibrio todavía se resuelve
con matrices densas y la memoria crece con el cuadrado del horizonte.

`response` recibe cambios en los niveles de las entradas. Las fechas
omitidas tienen cambio cero. Varios anuncios se suman a primer orden.
Reutilice `linear` para otro calendario. El modelo cargado conserva en
memoria la última consulta y devuelve copias independientes. `cache=False`
omite esa memoria. Vuelva a cargar el archivo para cambiar la calibración.

Consulte `linear.summary()` para revisar las pendientes parciales por ambos
lados y los errores contables. Un cambio brusco de las restricciones activas
puede invalidar la aproximación local. Compare con soluciones no lineales.
Use `jacobian(dates=..., verify=True)` para calcular derivadas sobre la
transición declarada con verificaciones conjuntas de pendientes y nuevas
soluciones independientes.

## ¿Subir impuestos o bajar transferencias después de emitir deuda?

En `fiscal_closures.mod` se mantienen fijos el anuncio, la meta de deuda,
la distribución inicial y la velocidad del ajuste. Si la deuda heredada
supera la meta en 0.025, la corrección es `0.4 × 0.025 = 0.01`.
Con `tax_share=0` cada hogar recibe 0.01 menos. Con `tax_share=1` la
tasa sobre la nómina sube `0.01/(w*L)`. El pago depende del ingreso laboral.
Ambos tipos trabajan horas fijas y difieren en su paciencia.

```python
policy_file = files("puremacro.dp").joinpath("_examples/fiscal_closures.mod")
for tax_share in (0, 1):
    policy = pm.load(policy_file, params={"tax_share": tax_share})
    solved = policy.solve()
    print(tax_share, solved.path[["tau", "rebate", "C_impatient", "C_patient"]].head(3))
    print(solved.type_welfare[["welfare_percent", "losers"]])

study = pm.load(policy_file, params={"T": 40, "tax_share": 1})
outcomes = ["B", "C", "C_impatient", "C_patient", "tau"]
local = study.transition_jacobian(inputs=["stimulus"], dates=[1], outputs=outcomes)
print(local.summary())
h = 2e-5
slope = local.response(pd.DataFrame({"stimulus": [1.]}, index=[1]))
up, down = [study.transition(periods=40, paths={"stimulus": [0, .025 + sign*h]})
            for sign in (1, -1)]
np.testing.assert_allclose(slope, (up.path[outcomes] - down.path[outcomes]) / (2*h),
                           atol=1e-6, rtol=0)
print(slope.head())
```

`transition_jacobian` diferencia **la política declarada en el archivo**.
El pago es 0.025 y `h` es un incremento. El cambio unitario extrae la
pendiente. Multiplíquela por un cambio pequeño para predecir una diferencia
en niveles. Omita `dates` para incluir todas las fechas. Cada cambio se
conoce desde la fecha cero. Se mantienen fijas la distribución inicial y la
continuación terminal. Las decisiones y la distribución cambian en cada
fecha y en cada trayectoria de precios. Agrupar los cálculos ahorra tiempo.
El sistema de mercados sigue siendo denso y el costo aumenta rápidamente
con el horizonte.

Los diagnósticos comprueban las pendientes parciales y la respuesta
conjunta de precios y política. `verify=True` añade soluciones no lineales
con la mitad del paso. Compare con `jacobian(dates=[1], ...)` para la
evaluación secuencial. Use la transición no lineal para medir bienestar.

En la calibración de 120 periodos, el equivalente en consumo del tipo
impaciente es 0.0279% con impuestos y 0.0084% con recortes uniformes.
Para el paciente es 0.0108% y 0.0014%. Una media positiva puede ocultar
pérdidas. Con recortes pierden alrededor de 66% de los hogares impacientes
según la distribución inicial y cerca de 63% al refinar la malla.

## ¿Quién trabaja menos cuando sube el impuesto a la nómina?

En `fiscal_hours.mod` cada hogar elige el ahorro y las horas entre cero
y uno. Trabajar `h` cuesta `8*h^3/3` en utilidad. Esta calibración
ilustrativa implica una elasticidad de Frisch de 0.5. El ingreso laboral
depende de la productividad. La empresa contrata unidades de eficiencia
`L`. Para distinguir entre horas y trabajo efectivo por grupo bastan
tres líneas del bloque `aggregates`.

```text
aggregates;
    C = by_type(c);
    H = by_type(hours);
    labor = by_type(hours*exp(z));
end;
```

`by_type` es una extensión de PureMacro para los modelos de hogares.
Genera el promedio poblacional `H` y las medias condicionales
`H_impatient` y `H_patient` con los nombres y las proporciones de `types`.
Las ecuaciones de equilibrio, las comprobaciones contables y los
jacobianos admiten esos mismos nombres. Los sufijos se aplican a toda
la expresión. Para obtener la contribución de un grupo, multiplique su
media por su proporción en la población.

```python
hours_file = files("puremacro.dp").joinpath("_examples/fiscal_hours.mod")
hours_runs = [pm.load(hours_file, params={"tax_share": s}).solve() for s in (0, 1)]
for run in hours_runs:
    p = run.path
    np.testing.assert_allclose(p.H, .35*p.H_impatient + .65*p.H_patient, atol=1e-10)
    np.testing.assert_allclose(p.L, p.labor, atol=1e-8)
    print(p[["tau", "H", "H_impatient", "H_patient", "L"]].head(3))
    print(run.type_welfare[["welfare_percent", "losers"]])

cuts, tax = hours_runs
np.testing.assert_allclose(cuts.initial.distribution, tax.initial.distribution, atol=1e-10)
for i, group in enumerate(cuts.type_welfare.index):
    mass = cuts.initial.distribution[i]
    prefer_cuts = cuts.cev_percent[i] - tax.cev_percent[i] > cuts.welfare_threshold_percent
    print(group, mass[prefer_cuts].sum() / mass.sum())
```

En la fecha 2 la tasa pasa de 5% a 6.678% cuando el impuesto financia
el pago. Las horas medias bajan 0.630% respecto al nivel inicial. Con
recortes de transferencias suben 0.052%. Antes de conocer su riqueza
y productividad iniciales, ambos tipos prefieren el impuesto. Una vez
que conocen su situación, el 59.6% del grupo menos paciente prefiere
los recortes. El último ciclo compara las dos políticas en el mismo
estado. Las diferencias de hasta 0.0001 puntos porcentuales se consideran
indeterminadas. La columna `losers` compara cada política con la economía sin
reforma.

Al pasar de 160 a 320 puntos en la malla de activos, el 59.6% cambia
a 60.2%. La fracción del mismo grupo que pierde con recortes frente a
la economía sin intervención cambia de 49.2% a 55.7%. En esta segunda
comparación la mayoría depende de la malla. Son resultados del modelo
para una elasticidad concreta de oferta laboral.

## ¿Cómo calibrar las preferencias a partir de las horas y el capital?

En `calibration_targets.mod` el impuesto inicial a la nómina es de 5%.
Elegimos la desutilidad del trabajo `chi` y el factor de descuento `beta`
para que las horas medias sean 0.4 y el capital equivalga a tres años de
producción. Ambas metas son ilustrativas. En este modelo de un activo
se agrega el siguiente bloque después de asignar los parámetros. Es una
extensión de PureMacro para hogares que Dynare no interpreta.

```text
targets;
    [solve_for='chi',lower=1,upper=30] H=Hbar;
    [solve_for='beta',lower=.85,upper=.98] K/Y=3;
end;
```

Los valores `chi=7` y `beta=.955` son conjeturas iniciales. Al cargar
el archivo se ajustan simultáneamente ambos parámetros, el capital,
el trabajo efectivo y la transferencia. El lado izquierdo admite
expresiones agregadas, incluidas las medias por tipo. El derecho debe
ser independiente de los parámetros por calibrar. Los límites numéricos
son opcionales. Se requiere una meta independiente por parámetro y un
punto inicial en el que el problema del hogar tenga solución.

```python
target_file = files("puremacro.dp").joinpath("_examples/calibration_targets.mod")
matched = pm.load(target_file)
fit = matched.spec.calibration
print(fit.summary())
print(fit.jacobian)
assert fit.rank == 2 and fit.market_residual < 1e-8
np.testing.assert_allclose(fit.targets.achieved, [.4, 3.], atol=1e-8)
reform = matched.solve()
print(reform.path[["tau", "H", "K", "Y"]].iloc[[0, -1]])
np.testing.assert_allclose(reform.initial.levels.r, .36/3 - .08, atol=1e-8)
assert reform.terminal.levels.H < .4

fixed = pm.load(target_file, params={**fit.parameters, "Hbar": .43})
assert not fixed.spec.calibration.fitted
np.testing.assert_allclose(fixed.spec.calibration.targets.residual, [-.03, 0.], atol=1e-8)
```

Con 160 nodos de activos se obtiene `chi` cercano a 4.865 y `beta`
cercano a 0.9601. La productividad marginal del capital implica una
tasa de interés neta de 4%. Al subir el impuesto a 10%, las horas de
largo plazo bajan a 0.3892. Las preferencias permanecen fijas durante
la transición. Pasar todos los parámetros calibrados en `params` los
mantiene fijos al volver a cargar el archivo o cambiar una meta. Aquí
la diferencia entre las horas obtenidas y las deseadas es −0.03.

Cada fila del jacobiano mide cómo cambia un momento al restablecerse
el equilibrio. Las columnas corresponden a los parámetros. El rango
numérico completo indica identificación local. No garantiza la unicidad
global. El programa rechaza un rango insuficiente y verifica las metas
resolviendo de nuevo el equilibrio estacionario. Con parámetros fijos
reporta discrepancias sin verificar el rango. Las opciones `--check`
y `--explain` sólo revisan las declaraciones y los valores iniciales.

En `fiscal_targets.mod` se varía `nu` para cambiar la elasticidad de
Frisch `1/nu` y se ajusta sólo `chi` a las horas iniciales. Conviene
mantener ese valor al comparar las reglas de pago o reducir la dotación
de tiempo `Tmax`.
Con `Tmax=0.6` cerca del 11% de los hogares trabaja todo el tiempo
disponible. Con `chi=8`, la media de horas queda por debajo de la meta
original. Multiplique `run.hours` por `Tmax` para convertir la decisión
del hogar a unidades de tiempo. `H` ya está en esas unidades y `at_cap`
mide la proporción de hogares que alcanzan el límite.
