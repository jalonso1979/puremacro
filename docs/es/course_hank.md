> 🇬🇧 [English](../course_hank.md) · 🇪🇸 Español

# 9. Política monetaria con hogares heterogéneos

[Descargar el cuaderno](tutorials/course_hank.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

¿Un endurecimiento monetario seis veces mayor reduce la producción seis veces más? ¿Qué cambia si la sorpresa monetaria tiene signo opuesto? En esta práctica resolveremos un modelo neokeynesiano con agentes heterogéneos (HANK) y un activo, descompondremos los mecanismos de transmisión y comprobaremos si un residuo pequeño en el mercado de bienes basta para confiar en una transición.

Ejecuta los seis bloques de Python en orden. Las cifras ilustran un modelo trimestral y dependen de su calibración. Carecen de interpretación empírica directa.

## 1. Resolver el problema de los hogares y el equilibrio lineal

Los hogares afrontan riesgo idiosincrático de ingresos, eligen consumo y ahorro y no pueden endeudarse. La deuda pública, constante en términos reales, constituye el activo de los hogares. Un impuesto proporcional sobre la renta laboral financia los intereses de esa deuda. Los hogares difieren en la fracción de una unidad adicional de efectivo que gastan, su propensión marginal a consumir (PMC).

Usaremos utilidad logarítmica, factor de descuento 0.98, tasa real trimestral de equilibrio del 1%, 144 nodos de activos hasta 80 y 100 trimestres. Hacemos explícitas estas decisiones para poder variar la paciencia sin cambiar la malla en un ejercicio posterior.

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from puremacro.models.hank_sequence_space import (
    solve_hank_sequence_space, solve_nonlinear_transition,
)
from puremacro.validation import audit_result

T, rho = 100, .7
settings = dict(T=T, beta=.98, gamma=1., r_ss=.01, phi_pi=1.5, kappa=.1,
                n_a=144, a_max=80., shock_magnitude=.0025, shock_rho=rho)
ss = solve_hank_sequence_space(**settings)
assert ss.ss_converged
np.testing.assert_allclose(ss.distribution.sum(), 1., atol=1e-12, rtol=0.)
np.testing.assert_allclose(ss.trans_matrix @ ss.distribution.ravel(),
                           ss.distribution.ravel(), atol=1e-11, rtol=0.)
Y0 = ss.steady_state_consumption
print(Y0, ss.government_debt, ss.tax_rate)
print(ss.steady_state_mpc, ss.mpc_distribution.iloc[[0, -1]])
```

La PMC agregada es aproximadamente 0.165. El decil con menos riqueza gasta alrededor de 0.909 de cada unidad adicional de efectivo, frente a 0.037 en el decil superior. Una variación en los rendimientos reales redistribuye recursos entre los propietarios de activos y los trabajadores. El efecto agregado depende también de la sustitución intertemporal. La PMC de un ingreso extraordinario resulta insuficiente para predecir la respuesta de la producción.

## 2. Descomponer la respuesta de primer orden

Sea \(z_t=0.0025(0.7)^t\) una sorpresa en la regla monetaria que se anuncia en la fecha cero junto con su trayectoria posterior. Las desviaciones de la inflación y de la tasa real ex ante cumplen

\[
\pi_t=\kappa\,dY_t+\beta\pi_{t+1},\qquad
dr_t=z_t+\phi_\pi\pi_t-\pi_{t+1},\quad \pi_T=0.
\]

La tasa \(dr_t\) se aplica al ahorro entre \(t\) y \(t+1\). El rendimiento de los activos con los que se llega a la fecha cero está predeterminado. Como el gasto público permanece fijo, \(dY=dC\). Las matrices jacobianas de los hogares relacionan trayectorias de tasas reales y producción con el consumo. La fila \(t\), columna \(s\) de `jacobian_c_r` mide la respuesta en \(t\) a una variación de la tasa en \(s\).

```python
z = .0025 * rho**np.arange(T)
pi_next = np.r_[ss.irf_inflation[1:], 0.]
np.testing.assert_allclose(ss.irf_rate, z + 1.5*ss.irf_inflation - pi_next, atol=1e-12)
channels = pd.DataFrame({
    "shock": ss.jacobian_c_r @ z,
    "income": ss.jacobian_c_y @ ss.irf_output,
    "rate_feedback": ss.jacobian_c_r @ (ss.irf_rate - z),
})
np.testing.assert_allclose(channels.sum(axis=1), ss.irf_output, atol=1e-12)
print(100 * channels.head(4) / Y0)
print(100 * ss.irf_output[0] / Y0)
```

En el momento del anuncio, la innovación monetaria por sí sola aporta −0.643% de la producción de estado estacionario a través de la matriz de sensibilidad a las tasas. La respuesta del ingreso añade −0.095% y la reacción endógena de las tasas compensa +0.304%. La suma da −0.435%. Los tres términos pertenecen al mismo equilibrio de primer orden. Interpretar cada uno como un experimento independiente perdería la interacción entre ellos.

## 3. Resolver y auditar las transiciones no lineales

Para una trayectoria provisional de la producción, el algoritmo parte de una continuación estacionaria y calcula las decisiones de los hogares hacia atrás. Después propaga la distribución hacia delante desde la población estacionaria inicial. Las iteraciones de Broyden ajustan la producción hasta equilibrar el mercado de bienes en cada fecha. El problema de los hogares es no lineal y la curva de Phillips y la regla monetaria conservan la forma lineal anterior.

```python
def experiment(bp, horizon=T, model=ss):
    path = solve_nonlinear_transition(
        model, shock_seq=bp/10000 * rho**np.arange(horizon),
        shock_var="monetary", horizon=horizon, tol=1e-10, retain_audit_paths=True,
    )
    assert path.converged
    goods = path.irf_output_nonlinear - path.irf_consumption_nonlinear
    np.testing.assert_allclose(goods, path.residuals, atol=1e-12, rtol=0.)
    assert np.max(abs(goods)) < path.tol
    return path

def checks(path):
    return audit_result(path).to_dataframe().set_index("check")

paths = {bp: experiment(bp) for bp in (25, 150, -150)}
np.testing.assert_allclose(paths[25].linear_path, ss.irf_output, atol=1e-12)
for bp, p in paths.items():
    report = checks(p)
    assert not (report.status == "failed").any()
    print(bp, p.iterations, max(abs(p.residuals)), 10000*p.irf_rate_nonlinear[0])
    print(100*p.linear_path[0]/Y0, 100*p.nonlinear_path[0]/Y0)

watch = ["household_goods_market", "household_euler_kkt", "distribution_transport",
         "upper_boundary_mass", "asset_bounds", "asset_lottery_accounting"]
print(checks(paths[150]).loc[watch, ["value", "tolerance", "status"]])
```

| Innovación en puntos básicos trimestrales | Cambio lineal en producción | Cambio no lineal en producción | Cambio no lineal en la tasa real |
|---:|---:|---:|---:|
| +25 | −0.435% | −0.434% | +13.57 pb |
| +150 | −2.609% | −2.581% | +81.84 pb |
| −150 | +2.609% | +2.637% | −80.80 pb |

La innovación entra en la regla. En esta calibración la reacción de la inflación reduce el movimiento efectivo de la tasa real. El máximo residuo del mercado de bienes es inferior a \(10^{-10}\). Conservar las trayectorias de los hogares permite [comprobaciones adicionales](result_audits_extended.md) de los presupuestos, el transporte de la distribución y la agregación. Examina cada estado. Una fila `not_checked` indica que esa prueba quedó sin realizar.

## 4. Mostrar el error de aproximación

Representa las desviaciones como porcentaje de la producción estacionaria. En el panel derecho un punto básico de producción equivale al 0.01% de su nivel estacionario. La leyenda expresa las innovaciones monetarias en puntos básicos de la tasa.

```python
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
t = np.arange(16)
for (bp, p), color, line in zip(paths.items(), ["#5b677a", "#b5472e", "#00746c"],
                               [":", "-", "--"]):
    style = dict(color=color, ls=line, lw=2, label=f"{bp:+} pb")
    axes[0].plot(t, 100*p.nonlinear_path[t]/Y0, **style)
    axes[1].plot(t, 10000*(p.nonlinear_path[t]-p.linear_path[t])/Y0, **style)
for ax, title in zip(axes, ["Producción no lineal (%)", "No lineal menos lineal (pb de producción)"]):
    ax.axhline(0, color="0.65", lw=.7, zorder=0)
    ax.set(title=title, xlabel="Trimestres desde la sorpresa", xticks=[0, 4, 8, 12, 15])
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False)
plt.show()
```

La respuesta lineal es exactamente proporcional al choque. En la solución no lineal, el endurecimiento de 150 puntos básicos reduce la producción menos de seis veces la respuesta a 25 puntos básicos. Una expansión de 150 puntos básicos aumenta la producción más de lo que la reduce un endurecimiento de igual tamaño. Ambos resultados dependen del modelo y de la calibración.

## Ejercicios y soluciones razonadas

### A. ¿Importa ampliar el horizonte para evaluar los primeros cuatro años?

Compara los primeros 16 trimestres usando horizontes de 20, 60, 100 y 160 trimestres. Mantén el proceso del choque y la convención terminal. Explica por qué un residuo pequeño a 20 trimestres no responde a la pregunta.

**Solución.** Calcula la máxima diferencia absoluta de producción en la ventana común respecto a la solución más larga.

```python
long_path = experiment(150, 160)
for horizon in (20, 60, 100):
    p = paths[150] if horizon == 100 else experiment(150, horizon)
    gap = 100 * max(abs(p.nonlinear_path[:16] - long_path.nonlinear_path[:16])) / Y0
    print(horizon, gap, max(abs(p.residuals)))
```

Frente al horizonte de 160 trimestres, la solución a 20 trimestres difiere en unos 0.00233 puntos porcentuales durante los cuatro primeros años. A 60 trimestres la diferencia es de aproximadamente 0.0000022 puntos porcentuales. Cada solución satisface sus propias ecuaciones de horizonte finito. La comparación mide la sensibilidad al supuesto de continuación y a la parte omitida del choque.

### B. ¿Puede haber equilibrio en el mercado de bienes mientras una decisión de ahorro sale de la malla?

Cambia el factor de descuento a 0.985 manteniendo fijas la malla y la innovación monetaria. Examina la auditoría antes de interpretar la respuesta.

**Solución.** Comprueba la política en el extremo superior de la malla por separado del equilibrio de bienes.

```python
patient = solve_hank_sequence_space(**{**settings, "beta": .985})
assert patient.ss_converged
stress = experiment(150, model=patient)
audit = checks(stress)
print(audit.loc[watch, ["value", "tolerance", "status"]])
print(audit.index[audit.status == "failed"].tolist())
```

Con esta malla, el caso de mayor paciencia equilibra el mercado de bienes pero algunas decisiones deseadas de activos exceden el límite superior en unas 0.229 unidades. La masa de población en esa frontera es insignificante, de modo que la contabilidad agregada puede parecer precisa aun cuando la política incumpla una condición puntual de factibilidad. Evita sacar conclusiones sobre los hogares más ricos de esta simulación. Prueba mallas más amplias y más densas por separado, examina la mayor infracción y la masa afectada, y documenta los fallos pendientes. Cambiar la paciencia modifica el modelo económico y no corrige un fallo numérico para una calibración dada.

Para profundizar, consulta [los métodos en el espacio de secuencias](hank_ssj_and_aggregate_risk.md) y [las transiciones no lineales](hank_nonlinear.md). Este capítulo condiciona las expectativas a una sola sorpresa y a su trayectoria conocida. Una sucesión de innovaciones imprevistas o incertidumbre agregada requiere otro tratamiento de las expectativas.
