> 🇬🇧 [English](../two_asset_transition.md) · 🇪🇸 Español

# ¿Quién aumenta el gasto cuando la deuda pública sube durante un periodo?

[Descargar el cuaderno](tutorials/two_asset_transition.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

El gobierno coloca bonos de corto plazo hoy y los paga en el periodo siguiente. ¿Cuánto del aumento inicial del consumo corresponde a hogares que empezaron sin activos líquidos? Compare este ejercicio con una subida temporal de la tasa en la regla monetaria. Ambos experimentos son teóricos. El programa propaga la masa de probabilidad directamente, sin generar historias de hogares ni de choques.

## 1. Parta del equilibrio en ambos mercados

Consulte [el ejercicio estacionario](dp_two_asset_economy.md) para revisar el presupuesto, los costos de ajuste y la valoración de los activos. Instale esta versión con `python -m pip install -e . matplotlib`. El bloque `hank_policy` especifica el cierre macroeconómico y conserva las cantidades declaradas de bonos y perpetuidades. Es una extensión de PureMacro.

```python
from importlib.resources import files
from pathlib import Path

import numpy as np
import puremacro as pm

source = Path(str(files("puremacro.dp").joinpath("_examples/two_asset_hank.mod")))
print(source.read_text())
model = pm.load(source)
print(model.diagnose(strict=True))
ss = model.steady_state()
print(ss.levels.round(6))
```

La tasa inicial y el precio de la perpetuidad equilibran los dos mercados. La producción es igual a las horas comunes de trabajo. Un sindicato fija el salario real y las empresas pagan por ajustar precios. El salario estacionario es \(1/\mu\), donde \(\mu\) es `markup`. Se calibra la desutilidad del trabajo para reproducir la producción inicial. En `ss.levels` el campo `w` mide el ingreso disponible por unidad de eficiencia. En las transiciones esta magnitud se llama `income` y el salario real se llama `wage`.

## 2. Anuncie la trayectoria completa en la fecha cero

`monetary` es la desviación aditiva en la regla nominal, en tasas decimales por periodo. `debt` es la desviación del **saldo al cierre del periodo** respecto del estacionario, en unidades de producto. Los instrumentos omitidos permanecen en su nivel inicial. Se añaden diez puntos básicos a la regla o se emiten 0.001 unidades de deuda. La respuesta de la inflación modifica la tasa nominal efectiva.

\[
 i_t=\bar r_b+\phi\pi_t+\epsilon_t,\qquad
 1+r_{b,t}=\frac{1+i_{t-1}}{1+\pi_t},\qquad
 1+r_{a,t}=\frac{q_t+\kappa_c}{q_{t-1}}.
\]

El cupón real es \(\kappa_c\). Los rendimientos iniciales utilizan la tasa nominal y el precio heredados. Los impuestos financian amortizaciones netas y cupones, de forma que \(Tax_t=(1+r_{b,t})B_{t-1}-B_t+\kappa_c U\). La emisión reduce temporalmente los impuestos. Al volver al saldo inicial se paga la deuda adicional.

```python
T = 24
J = ss.jacobian(periods=T)
print(J.outputs, J.condition_number)
print(J.matrix("C", "monetary")[:3, :3])
pulse = np.zeros(T)
pulse[0] = .001
policy = {"monetary": pulse}
linear = J.apply(paths=policy)
neutral = J.transition(paths={"monetary": np.zeros(T)})
tight = J.transition(paths=policy)
issue = J.transition(paths={"debt": pulse})
for case in (tight, issue):
    changes = case.levels - neutral.levels
    print(changes[["nominal", "r_b", "q", "Tax", "C", "Y"]].head())
    print(case.residual_history)
print(linear.C.iloc[0], (tight.levels.C - neutral.levels.C).iloc[0])
```

`J.matrix("C", "monetary")[t, s]` mide la respuesta en \(t\) a un cambio unitario en \(s\) anunciado desde la fecha cero. Los elementos sobre la diagonal captan anticipación. El programa combina las derivadas de los hogares con las ecuaciones de precios, trabajo, bonos y perpetuidades. `apply` presenta cambios de primer orden. `transition` parte del jacobiano, resuelve las decisiones hacia atrás y propaga la masa hacia adelante hasta equilibrar los mercados. La tabla presenta **niveles**. Restar la trayectoria neutral cancela también las pequeñas desviaciones numéricas de la iteración estacionaria.

Con 36 nodos por activo, el consumo cae alrededor de 0.071% al subir la tasa y aumenta cerca de 0.049% con la emisión. Para un solo ejercicio use `model.transition(periods=T, paths=policy)`. Para varios, reutilice `J`.

## 3. Mantenga fija la composición de los grupos

Las contribuciones incorporan el peso de cada grupo y suman el consumo agregado. Compare la variación porcentual de un grupo con su contribución al cambio del total. Conserve la clasificación de la fecha cero aunque después los hogares compren bonos.

```python
for case in (tight, issue):
    impact = case.levels.iloc[0]
    change = impact - neutral.levels.iloc[0]
    np.testing.assert_allclose(change.C_zero + change.C_positive, change.C, atol=1.e-12)
    print("mass", impact.mass_zero)
    for key in ("C_zero", "C_positive"):
        print(key, 100 * change[key] / neutral.levels[key].iloc[0], "%")
    print("C_zero / ΔC", change.C_zero / change.C)
```

Aproximadamente el 43% de la masa inicial carece de riqueza líquida. A este grupo corresponde cerca del 93% del incremento inicial del consumo tras la emisión temporal. Incluye hogares con activos ilíquidos. La composición y la respuesta son resultados del modelo. La masa en el límite de la malla puede variar con la resolución.

## 4. Compruebe el horizonte y la malla

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
for path, label in [(tight, "monetary"), (issue, "debt")]:
    change = path.levels.C / neutral.levels.C - 1
    ax.plot(change.index[:9], 100 * change.iloc[:9], "o-", label=label)
ax.axhline(0, color=".5", lw=.8)
ax.set(xlabel="t", ylabel="ΔC (%)")
ax.legend()
plt.show()

for path in (tight, issue):
    report = path.validate(strict=True, tolerances={"continuation_gap": 1.e-6,
                                                  "distribution_tv": 1.e-4})
    print(report.metadata["boundary"])
    print(path.diagnostics[["kkt", "budget", "mass_error"]].max())
    print(path.continuation[["liquid_gap", "illiquid_gap"]])
```

La última fecha de equilibrio es \(T-1\). En \(T\) se fijan la inflación, la producción, el salario y el precio de la perpetuidad en sus niveles estacionarios. Se incorporan amortizaciones y ganancias de capital y se utilizan los valores marginales estacionarios del periodo siguiente. `continuation` muestra la fecha adicional por separado. En ella no se impone el equilibrio. `continuation_gap` mide el mayor residuo de mercado escalado y `distribution_tv` la distancia de variación total entre la distribución de entrada y la estacionaria. Las pruebas son informativas salvo que especifique tolerancias.

Pruebe ocho fechas y luego 48. Revise el cierre antes de aceptar las respuestas iniciales. Con ocho fechas, la distancia para el ejercicio de deuda ronda 0.00135 y excede la tolerancia elegida. Repita con `pm.load(source, params={"nodes": 56})`. El consumo, los saldos y la composición de los grupos pueden converger a ritmos distintos.

## Ecuaciones y límites

Defina \(M_t=E_t[z c_t^{-\gamma}]/\bar z\), una media transversal. Con elasticidad de Frisch \(\nu\), el sindicato impone \(w_t M_t/(\bar w\bar M)=(Y_t/\bar Y)^{1/\nu}\). Sea \(p_t=\log(1+\pi_t)\). Aquí `kappa` es la pendiente de precios \(k\). La ecuación de precios y el costo real de ajuste son

\[
 p_t=k(w_t-\bar w)+\frac{Y_{t+1}p_{t+1}}{Y_t(1+r_{b,t+1})},\qquad
 \mathrm{adj}_t=\frac{\mu Y_t p_t^2}{2k(\mu-1)}.
\]

El ingreso disponible por unidad de eficiencia es \((Y_t-\mathrm{adj}_t-Tax_t)/\bar z\). El consumo y los dos costos de ajuste agotan la producción. Es un equilibrio local de previsión perfecta con intervenciones temporales. No establece unicidad global, bienestar ni respuestas ante incertidumbre agregada persistente. Trayectorias grandes pueden salir del dominio factible. Se rechazan mercados sin equilibrar, pisos numéricos de consumo, decisiones en los topes artificiales y errores de Euler excesivos en los nodos.
