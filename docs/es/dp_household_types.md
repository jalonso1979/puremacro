> 🇬🇧 [English](../dp_household_types.md) · 🇪🇸 Español

# ¿Puede una reforma elevar el bienestar aunque pierda la mayoría?

[Descargar el cuaderno](tutorials/dp_household_types.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

Este ejercicio usa el código de desarrollo. Instálelo con `python -m pip install -e . matplotlib` desde la raíz del repositorio en el entorno del cuaderno.

En [la economía con transferencias uniformes](dp_economy.md), los hogares difieren en riqueza e ingresos corrientes. Agreguemos una diferencia permanente en la valoración del futuro. Mantendremos la misma trayectoria del impuesto a la nómina en dos reformas. La primera devuelve la recaudación por partes iguales. La segunda reserva el 15% del presupuesto para los hogares menos pacientes. ¿Cuál eleva más el bienestar ex ante? ¿Cuál beneficia a más personas?

## Declara la composición de la población

El modelo que viene con el paquete añade este bloque al problema de ahorro común.

```text
types;
    impatient=[share,beta_low];
    patient=[1-share,beta_high];
end;
```

Cada renglón especifica una **proporción de la población y un factor de descuento**, en ese orden. Aquí el 35% de los hogares tiene \(\beta=0.92\) y el 65% tiene \(\beta=0.94\). Las proporciones deben ser positivas y sumar uno. Cada factor de descuento debe estar estrictamente entre cero y uno. Los nombres funcionan como indicadores en la ecuación de ingreso y en `aggregates`. Por ejemplo, `patient_assets=patient*a;` integra los activos de los hogares pacientes sobre la población total. Divide entre su proporción para obtener el promedio dentro del grupo.

El bloque `types` sustituye el requisito de un `beta` común. Con tipos explícitos, consulta los factores de descuento en `m.types`. Un parámetro llamado `beta` entra en la calibración de cada tipo solo si se usa en su expresión. Al omitir el bloque se conservan el modelo de un solo tipo y las dimensiones originales de sus arreglos.

```python
from importlib.resources import files
import numpy as np
import puremacro as pm

source = files("puremacro.dp").joinpath("_examples/redistribution_types.mod")
print(source.read_text())
model = pm.load(source)
m = model.spec
print(model.diagnose(strict=True))
uniform = model.solve()
print(uniform.initial.type_levels)
print(uniform.type_welfare)
print(uniform.validate(required=["type_mass", "market", "accounting", "tail"], strict=True))
```

La empresa contrata a ambos tipos al mismo salario y paga un rendimiento común. Comparten la malla de activos, el límite de endeudamiento, la aversión al riesgo, la oferta fija de trabajo y el proceso de Markov de los ingresos. Cada hogar conserva su tipo. Dados unos precios de prueba, el método de la malla endógena resuelve una política para cada tipo. Cada política determina su propia distribución invariante. Dadas las distribuciones condicionales \(\mu_i\) y las proporciones \(p_i\), el mercado de capital se equilibra cuando

\[
K=\sum_i p_i \int a\, d\mu_i(a,z).
\]

La distinción es importante. Una sola ecuación de invariancia para todos los tipos permanentes deja indeterminados sus tamaños relativos. Verifica también que \(\beta_i(1+r)<1\) para **cada** tipo en la conjetura inicial de precios estacionarios.

## Verifica la población antes de interpretar el bienestar

Los ejes de `distributions` son (fecha, tipo, activos, estado de ingreso). El arreglo contiene la masa **conjunta** y ya incorpora las proporciones. Las políticas llegan hasta la fecha \(T-1\) y las distribuciones hasta \(T\). Los ejes de `cev_percent` son (tipo, activos heredados, estado inicial de ingreso), en el orden de declaración.

```python
mu = uniform.distributions
weights = uniform.initial.type_levels.share.to_numpy()
mass = mu.sum(axis=(2, 3))
np.testing.assert_allclose(mass, np.broadcast_to(weights, mass.shape), atol=1e-11, rtol=0)
holdings = mu.sum(axis=3) @ m.assets
np.testing.assert_allclose(holdings[:-1].sum(axis=1), uniform.path.K, atol=1e-8, rtol=0)
np.testing.assert_allclose(holdings[1:].sum(axis=1), uniform.path.next_assets, atol=1e-9, rtol=0)
print(uniform.initial.levels.K, uniform.terminal.levels.K)
print(uniform.welfare_percent, uniform.welfare_shares())
print(uniform.welfare_shares(household_type="patient", threshold_percent=0.01))
```

Con 240 nodos y 160 periodos, cada hogar del grupo menos paciente tiene inicialmente 1.495 unidades de capital en promedio, frente a 6.550 en el grupo más paciente. La reforma uniforme reduce el capital agregado de 4.781 a 4.724. Entre los menos pacientes, el bienestar ex ante aumenta en el equivalente al 0.686% del consumo inicial y el 75.0% gana. Entre los pacientes las cifras son 0.476% y 89.1%. Una ganancia ex ante mayor puede coexistir con una proporción menor de beneficiarios.

## Cambia la distribución de las transferencias

En ambos ejercicios, el impuesto sube de 5% a 8% en la fecha 1 y a 12% en la fecha 2. Si \(D_t\) es la recaudación por persona, \(q\) la proporción reservada y \(p\) la proporción de impacientes, la transferencia es

\[
D_t\left(1-q+\frac{q}{p}\,\mathbf{1}_{\{\mathrm{impaciente}\}}\right).
\]

Fija `target` en 0.15 a partir de la fecha 0. La trayectoria del impuesto proviene de `m.paths`. Si un insumo no tiene trayectoria explícita, se aplica de inmediato su nivel terminal. El presupuesto inicial es el mismo bajo ambas reglas. Los hogares pueden modificar su ahorro desde el anuncio.

```python
targeted = model.transition(
    periods=m.periods, paths=m.paths, terminal={**m.terminal, "target": 0.15}
)
for x in (uniform, targeted):
    x.validate(strict=True)
    np.testing.assert_allclose(x.path.paid, x.path.rebate, atol=1e-8, rtol=0)
    print(x.welfare_percent, x.winner_share)
    print(x.type_welfare[["welfare_percent", "winners", "losers", "unresolved"]])
assert targeted.welfare_percent > uniform.welfare_percent
assert targeted.winner_share < 0.5 < uniform.winner_share
```

| Regla | Bienestar agregado (%) | Proporción que gana | Bienestar de impacientes (%) | Bienestar de pacientes (%) |
|---|---:|---:|---:|---:|
| Uniforme | +0.560 | 84.18% | +0.686 | +0.476 |
| 15% reservado | +0.921 | 35.03% | +3.971 | −0.999 |

Ambos renglones comparan cada reforma con el **mismo estado estacionario original**. Las proporciones de ganadores se refieren a esa base. Por sí solas, no indican cuántas personas prefieren una reforma a la otra. Para estudiar esa pregunta, compara los equivalentes de consumo en cada estado heredado y usa los pesos iniciales de la población.

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True, layout="constrained")
mask = m.assets <= 15
for i, name in enumerate(m.types):
    ax = axes[i]
    for x, rule in [(uniform, "target = 0"), (targeted, "target = 0.15")]:
        ax.plot(m.assets[mask], x.cev_percent[i, mask, 1], label=rule)
    ax.axhline(0, color="0.4", lw=0.8)
    ax.set(title=f"{name}, z = {m.efficiency[1]:.2f}", xlabel="a")
    ax.legend()
axes[0].set_ylabel("CEV (%)")
plt.show()
```

La gráfica mantiene el ingreso corriente en el estado intermedio. El cuadro incluye también los estados alto y bajo. Dentro de una banda de ±0.0001% del consumo base, la clasificación predeterminada queda sin resolver. La banda no acota el error numérico.

## Qué supone el criterio de bienestar

Sea \(V_i^s\) la utilidad descontada de por vida en el escenario \(s\). El criterio agregado es

\[
W^s=\sum_i p_i(1-\beta_i)\int V_i^s(a,z)\,d\mu_i^0(a,z).
\]

El factor \(1-\beta_i\) da a un flujo constante de consumo el mismo peso por persona, independientemente de su paciencia. `welfare_percent` mide el cambio porcentual común en el consumo base que iguala el bienestar de la reforma bajo este criterio. Promediar las ganancias porcentuales individuales suele dar otra respuesta. `type_welfare` reporta el equivalente condicional a cada tipo.

Este ejercicio ilustrativo supone que el gobierno observa la paciencia. La oferta laboral es fija, los hogares conservan su tipo y no hay incertidumbre agregada. Asignar las transferencias en función de un ingreso observable sería otra política.

## Dos verificaciones

1. Usa `params={"beta_low": 0.94}` en `pm.load`. Con transferencias uniformes ambas políticas de ahorro deben coincidir y reproducir el capítulo de un solo tipo. Mantén `target=0` para esta prueba.
2. Repite con `params={"nodes": 480, "T": 220}`. Las ganancias agregadas rondan 0.558% y 0.920%, con 83.98% y 35.03% de ganadores. Varía un ajuste a la vez para atribuir los cambios. En `type_welfare` revisa el error máximo de Euler, la brecha terminal de activos y la distancia de variación total de cada tipo. Si un tipo falla la verificación terminal, el cálculo se detiene aunque la brecha agregada parezca pequeña.
