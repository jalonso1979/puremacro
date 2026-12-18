> 🇬🇧 [English](../olg_reform.md) · 🇪🇸 Español

# 8. Un recorte de pensiones cuando el hogar puede aplazar la jubilación

[Descargar el cuaderno](tutorials/olg_reform.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

El gobierno baja la pensión por periodo del 30% al 20% del salario por unidad de eficiencia. Pagar una pensión menor reduce el gasto. Si los trabajadores aplazan la jubilación, aumenta el número de contribuyentes y disminuye el de beneficiarios. ¿Compensa la caída del impuesto a un hogar cercano a la jubilación?

El ejemplo de seis edades permite seguir a una cohorte desde el anuncio y separar el efecto de los precios del efecto de proteger a los jubilados. Los periodos y las preferencias son ilustrativos. No se ha calibrado el modelo para un país concreto.

## 1. Leer la economía

Ejecute los bloques de Python en orden. El archivo se instala con PureMacro. Los bloques `olg` y `reform` describen una economía de generaciones superpuestas. `dp.load_olg` valida la especificación sin resolverla. Para cambiar la función objetivo del hogar, consulte los [archivos ordinarios de programación dinámica](dp_modfiles.md).

```python
from dataclasses import replace
from importlib.resources import files

import numpy as np
from puremacro import dp

source = files("puremacro.dp").joinpath("_examples/pension_olg.mod").read_text()
print(source)
model = dp.load_olg(source)
print(model.age_weights.round(4))
```

- Entra una cohorte por periodo sin activos. La edad `j` y la fecha `t` empiezan en cero. Quien nace en `b` tiene edad `j = t - b`. Los pesos estacionarios por edad son proporcionales a \(1,s_0,s_0s_1,\ldots\) y suman uno. `survival[j]` es la probabilidad de llegar a la edad siguiente.
- Todos trabajan hasta la edad 2 inclusive. El trabajador elige la **primera edad de jubilación** entre 3, 4 y 5. La jubilación da derecho inmediato a pensión y ocio e impide volver a trabajar. La utilidad corriente es \(\log c+\ell\,1_{\rm jubilado}\), con `leisure` igual a \(\ell\). Todos deben haberse jubilado al llegar a la última edad.
- El gobierno anuncia la reforma al inicio de la fecha 0. Entra en vigor en `start = 1`. Los activos y las jubilaciones previas al anuncio proceden de la antigua economía estacionaria. Los hogares anticipan correctamente los impuestos y precios futuros.

## 2. Equilibrar los mercados

```python
cut = model.solve()
print(cut.summary())
for ss in (cut.initial, cut.terminal):
    print(ss.retirement_age, round(ss.capital, 5), round(ss.wage, 5), round(ss.tax, 5))
print(cut.path.loc[:4, ["capital", "labor", "wage", "gross_return", "tax"]].round(4))
```

En cada estado estacionario la población es estable y todos eligen la misma edad de jubilación. La jubilación pasa de **3 a 4**, el impuesto sobre la nómina baja del **23.56% al 8.07%** y el capital por persona aumenta de 0.3682 a 0.4625. En la fecha 1 el trabajo efectivo ya ha aumentado y el capital todavía se está ajustando. El salario baja de 0.5789 a 0.5365 y el rendimiento bruto sube de 1.3005 a 1.3796. Ambos precios se aproximan después a sus niveles de largo plazo conforme se acumula capital.

La producción es \(Y_t=A K_t^\alpha L_t^{1-\alpha}\). Las empresas pagan \(w_t=(1-\alpha)Y_t/L_t\) y el rendimiento bruto \(R_t=1-\delta+\alpha Y_t/K_t\). El trabajo efectivo \(L_t\) suma la eficiencia de quienes trabajan a cada edad, ponderada por sus pesos demográficos. Un trabajador recibe \((1-\tau_t)w_t e_j\) y un jubilado recibe \(\rho_{b,t} w_t\). En equilibrio, el impuesto sobre la nómina financia íntegramente las pensiones.

## 3. Seguir un hogar

La cohorte nacida en −2 ya dispone de capital al anunciarse la reforma. En la fecha 1 adquiere el derecho a jubilarse. Observe la fila de edad 3. Sus miembros siguen trabajando y ahorrando antes de jubilarse a los 4.

```python
fields = ["birth", "date", "age", "retired", "assets", "income", "saving", "consumption"]
life = cut.decisions.query("birth == -2")
print(life[fields].round(4).to_string(index=False))
np.testing.assert_allclose(life.consumption + life.saving,
                           life.gross_return * life.assets + life.income, atol=1e-10, rtol=0)
print(cut.cohorts.loc[-5:2, ["already_retired", "retirement_age", "cev_percent"]].round(3))
```

El presupuesto del hogar satisface

\[
c_{b,t}+s_j a_{b,t+1}=R_t a_{b,t}+y_{b,t},\qquad a_{b,t+1}\ge0 .
\]

Una anualidad actuarialmente justa cuesta \(s_j a_{b,t+1}\) hoy y entrega el capital \(a_{b,t+1}\) a cada superviviente en el periodo siguiente. Por tanto, `saving` es la prima y `next_assets` es el saldo de quien sobrevive. No hay herencias accidentales. El ingreso `y` corresponde al salario neto o a la pensión.

Para cada fecha de jubilación factible, el algoritmo elige el ahorro en un dominio continuo. Calcula el consumo inicial máximo sostenible a partir de los presupuestos en valor presente que terminan en cada edad restante. Entre restricciones de crédito activas, el consumo crece por un factor \(\beta R_{t+1}\). Si el saldo es cero puede crecer más deprisa. El algoritmo verifica presupuestos y condiciones de Euler y compara la utilidad restante bajo las distintas fechas de jubilación. Calcula las diferencias de utilidad a cada edad antes de descontarlas y sumarlas. Así conserva los incentivos a edades que pocos trabajadores alcanzan. En un empate exacto elige la jubilación más temprana. Con esta utilidad logarítmica se puede prescindir de una malla de activos.

## 4. Separar el efecto de los precios y el de la regla de transición

Fije los precios de los factores en sus valores del antiguo equilibrio y deje que los trabajadores y los impuestos se ajusten. Después, vuelva al modelo con producción y proteja únicamente a quienes ya se habían jubilado antes de la fecha 0. Su pensión sigue siendo el 30% del salario corriente. Un trabajador que se jubile en la fecha 0 queda fuera de la protección.

```python
old = cut.initial
fixed = replace(model, prices="fixed", wage=old.wage, gross_return=old.gross_return,
                alpha=None, delta=None, productivity=None)
partial = fixed.solve()
protected = dp.solve_olg(source, params={"protect_old": True})
for case in (partial, cut, protected):
    print(f"{case.path.loc[1, 'tax']:.3%}",
          case.cohorts.loc[[-4, -2, 0], "cev_percent"].round(2).tolist())
```

| Experimento | Impuesto en la fecha 1 | Nace en −4 | Nace en −2 | Nace en 0 |
|---|---:|---:|---:|---:|
| Precios de factores fijos | 8.07% | −3.72% | −1.42% | +9.59% |
| Producción y recorte general | 8.07% | −2.08% | +0.45% | +7.43% |
| Producción y protección de jubilados | 9.99% | +1.29% | +0.12% | +6.77% |

Las últimas tres columnas miden el **consumo equivalente durante la vida restante**. Un valor positivo indica en qué porcentaje tendría que aumentar el consumo a cada edad restante, manteniendo el antiguo plan, para alcanzar el bienestar de la reforma. El cálculo incorpora la utilidad del ocio. Sea \(D_i\) el descuento multiplicado por la probabilidad de supervivencia condicional desde la primera decisión afectada. La medida es \(100[\exp((V_{\rm reforma}-V_{\rm anterior})/\sum_i D_i)-1]\). Los pagos anteriores al anuncio ya se realizaron. Quienes entran a partir de la fecha 0 comparan toda su vida.

La cohorte nacida en −2 pierde con precios fijos y gana ligeramente al equilibrar los mercados. Mantiene activos mientras sube el rendimiento. Un jubilado nacido en −4 gana bajo la protección aunque su tasa de pensión permanezca igual. Los rendimientos y los salarios también afectan a ese hogar.

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(8, 4))
for result, label, color, marker in [
    (cut, "Recorte general", "#175C87", "o"),
    (protected, "Protección de jubilados", "#BD571E", "s"),
]:
    y = result.cohorts.loc[-5:6, "cev_percent"]
    ax.plot(y.index, y, label=label, color=color, marker=marker, linewidth=2)
ax.axhline(0, color="0.3", lw=0.8)
ax.axvline(-0.5, color="0.65", ls="--", lw=1)
ax.set(xlabel="Fecha de nacimiento (anuncio en 0)",
       ylabel="Consumo equivalente (%)",
       title="Ganancias y pérdidas por cohorte")
ax.legend(frameon=False)
fig.tight_layout()
plt.show()
```

## 5. Verificar el resultado

```python
p = cut.path
np.testing.assert_allclose(p.tax * p.wage * p.labor, p.pensions, atol=1e-8, rtol=0)
np.testing.assert_allclose(p.output + (1-model.delta)*p.capital,
                           p.consumption + p.next_capital, atol=1e-8, rtol=0)
np.testing.assert_allclose(p.next_capital[:-1], p.capital[1:], atol=1e-12, rtol=0)
print(cut.residual, cut.tail_error)

longer = replace(model, periods=80).solve()
np.testing.assert_allclose(p, longer.path.iloc[:len(p)], atol=1e-8, rtol=0)
unchanged = dp.solve_olg(source, params={"new_rate": model.pension})
assert unchanged.cohorts.cev_percent.abs().max() < 1e-8
```

`path` abarca las fechas de 0 a `periods - 1`. `decisions` sigue a cada cohorte incluida hasta la muerte, incluso después de ese intervalo. El índice de `cohorts` corresponde a la fecha de nacimiento. El algoritmo actualiza las tasas anticipadas del impuesto y, con producción, el capital por unidad de trabajo efectivo a partir de las decisiones que inducen esas trayectorias. `damping` representa la fracción de cada ajuste propuesto que se aplica. `residual` es la mayor discrepancia absoluta antes del ajuste en la tasa del impuesto o en \((K/L)/A^{1/(1-\alpha)}\). Así, el criterio de convergencia es independiente de las unidades de producción. En este ejemplo \(A=1\). Los residuos presupuestarios y de recursos en `path` se miden en las unidades originales del producto.

Una vez terminado el intervalo se fijan precios e impuestos en el nuevo estado estacionario. `tail_error` mide las mismas discrepancias durante las \(J-1\) fechas siguientes e incluye a supervivientes y nuevos hogares. Un horizonte corto puede generar precios terminales incompatibles. Pruebe `periods=5` en el archivo para ver el error y amplíe el horizonte para comprobar la estabilidad. El experimento con precios fijos supone un mercado de capital externo y omite la producción nacional y el residuo de recursos.

## 6. Comprobar si hay varios equilibrios

```python
example = replace(fixed, leisure=.47)
print([(ss.retirement_age, round(ss.tax, 5)) for ss in example.steady_states()])
assert [ss.retirement_age for ss in example.steady_states()] == [3, 4]
```

El impuesto sobre la nómina y el incentivo para seguir trabajando interactúan incluso con precios de los factores fijos. En este caso, tanto la edad 3 como la 4 pueden sostener una economía estacionaria. `steady_state()` produce un error si no encuentra un candidato único. Examine `steady_states()` y `steady_states(reformed=True)`. Seleccione una edad admisible con `steady_state(retirement_age=3)` o pase `initial_age` y `terminal_age` a `solve` para comparar trayectorias. Estas opciones seleccionan equilibrios estacionarios. La transición sigue exigiendo decisiones óptimas de los hogares.

## 7. Ampliar la vida laboral

Pruebe 24 grupos de edad, un perfil de ingresos que primero aumenta y luego disminuye, supervivencia decreciente y 100 fechas de equilibrio. La última probabilidad de supervivencia sigue siendo cero. El ejercicio cambia también las preferencias y la depreciación para ilustrar cómo modificar la especificación. Para aislar el efecto de la longevidad, mantenga los demás parámetros fijos y varíe solo la supervivencia.

```python
j = np.arange(24) / 24
profile = 1 + .35*np.sin(1.8*np.pi*j) - .30*j
survival = np.r_[1 - .12*np.exp(8*(j[:-1]-1)), 0.]
extended = replace(model, efficiency=profile, survival=survival, beta=.95,
                   eligibility=14, leisure=.35, delta=.075, periods=100)
experiment = extended.solve()
print(experiment.summary())
assert len(experiment.cohorts) == 123
```

Hay 23 cohortes iniciales y 100 nuevas. La edad de jubilación estacionaria pasa de 15 a 17. El impuesto sobre la nómina baja del 15.05% al 7.13% y el hogar que entra en la fecha 0 gana aproximadamente el 5.04%. Examine el bienestar de las cohortes con edades entre 14 y 17 al anunciarse la reforma. ¿Cuáles ya estaban jubiladas y cuáles ajustan sus planes?

## Alcance y problemas de convergencia

- El modelo incluye un perfil laboral determinista por cohorte, riesgo de mortalidad y tasas de pensión positivas. Excluye endeudamiento, herencias, crecimiento, riesgo agregado y deuda pública. La pensión se indexa al salario por unidad de eficiencia. `protect=true` conserva la tasa original y los pagos siguen respondiendo a los salarios.
- `efficiency` y `survival` deben tener la misma longitud. La eficiencia es positiva al entrar y no negativa en las demás edades. La supervivencia es positiva hasta la penúltima edad y cero en la última. La edad mínima de jubilación está entre 1 y \(J-1\).
- Use `prices=production` con `productivity`, `alpha` y `delta` o `prices=fixed` con `wage` y `gross_return`. Para cada edad de jubilación común se busca una raíz positiva del mercado de capital en un intervalo y se verifican los incentivos individuales. El algoritmo no enumera estrategias mixtas ni demuestra unicidad de las raíces continuas o de las trayectorias.
- La decisión discreta puede producir saltos entre trayectorias o exigir una tasa de nómina del 100%. Si la solución falla, el algoritmo informa del problema. Examine los candidatos estacionarios, pruebe un `damping` menor o un `max_iter` mayor y revise los residuos. Los valores predeterminados son 60 fechas, `tol=1e-9`, `damping=.4` y `max_iter=500`. Para \(T\) fechas, \(J\) edades y \(H\) edades posibles de jubilación se limita \((T+J-1)JH\) a un millón y \((T+J-1)J^2 H\) a cien millones.
- Para ejecutar un archivo guardado desde la terminal, use `puremacro-dp pension_olg.mod --explain` y luego `puremacro-dp pension_olg.mod --param protect_old=true`. Consulte el [ejemplo de pensiones con tres cohortes](pension_reform.md) para comparar con un ejercicio analítico con edades de jubilación fijas.
