> 🇬🇧 [English](../lifecycle.md) · 🇪🇸 Español

# ¿A qué edad se jubilarán los trabajadores?

[Descargar el cuaderno](tutorials/lifecycle.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

Una pensión más generosa eleva los ingresos al jubilarse. ¿Se jubilarán antes los trabajadores? ¿Trabajarán menos horas o ahorrarán menos? Calcule las tres respuestas para una cohorte y compruebe su sensibilidad al refinar la malla de activos.

Las cifras son **supuestos y resultados de un modelo teórico**. El algoritmo integra sobre el proceso de productividad y sigue las probabilidades de cada decisión en la malla sin generar historias individuales. Los precios y los impuestos son fijos. Una fuente externa financia el déficit de pensiones.

## 1. Leer la declaración de una cohorte

Ejecute `python -m pip install -e . matplotlib` desde la raíz de esta versión de desarrollo en el entorno del cuaderno.

```python
from importlib.resources import files
from pathlib import Path
import numpy as np
import puremacro as pm

path = Path(str(files("puremacro.dp").joinpath("_examples/lifecycle_claim.mod")))
print(path.read_text(encoding="utf8"))
model = pm.load(path)
print(model.spec.explain())
print(model.diagnose(strict=True))
```

Cada elemento del perfil por edad corresponde a un año, de los 58 a los 71. La probabilidad anual de supervivencia \(s_t\) se condiciona a haber alcanzado la edad \(t\). El cero final cierra el horizonte. Para los dos estados de productividad, `initial` indica las probabilidades al entrar y cada **fila** de la matriz de transición corresponde al estado actual. El trabajador observa su productividad antes de decidir.

Entre los 62 y los 65 años puede trabajar un año más o jubilarse de inmediato. La jubilación es irreversible. En ese mismo periodo se deja de trabajar y se empieza a cobrar la pensión. A los 66 se jubilan todos los que siguen activos. Jubilarse a la edad \(k\) fija el multiplicador \(f_k\) de `claim_factors`. En un año posterior \(t\) se recibe \(b_t f_k\). Aunque cambie la pensión base, el multiplicador permanece fijo.

## 2. Entender la decisión conjunta

Trabajadores y jubilados eligen ahorro no negativo \(a'\) en la misma malla finita. Sus restricciones presupuestarias dependen del rendimiento bruto \(R_t\), el salario \(w_t\), la eficiencia por edad \(e_t\), la productividad \(z\) y la tasa de cotización \(\tau_t\).

\[
\begin{aligned}
c+a' &= R_t a+(1-\tau_t)w_t e_t z n && \text{trabajador},\\
c+a' &= R_t a+b_t f_k && \text{jubilado}.
\end{aligned}
\]

El objetivo suma la utilidad actual \(u_\gamma(c)-\chi n^{1+\nu}/(1+\nu)\) y el valor esperado de continuación descontado por \(\beta s_t\). La utilidad del consumo es CRRA normalizada, logarítmica cuando \(\gamma=1\). No hay rentas vitalicias ni herencias. El ahorro de quienes fallecen sale de la cohorte. A la última edad se consumen todos los recursos.

Para cada ahorro factible, las horas \(n\) satisfacen \(\chi n^\nu c^\gamma=(1-\tau_t)w_t e_t z\) en el interior o alcanzan el límite de una unidad. Por inducción hacia atrás se comparan todos los nodos y, cuando es posible, la alternativa de jubilarse. Si hay empate exacto se prefiere seguir trabajando y, dentro de cada régimen, ahorrar menos. El método evita interpolar entre los dos regímenes.

```python
base = model.solve()
print(base.validate(required=["bellman", "hours", "valuation", "forward"], strict=True))
p = base.profile()
print(p[["alive", "claim", "retired", "hours", "assets", "consumption"]].round(4))
np.testing.assert_allclose(p.claim.cumsum(), p.retired, atol=1e-12)
np.testing.assert_allclose(p.assets.iloc[1:], p.saving.iloc[:-1], atol=1e-12)
np.testing.assert_allclose(p.consumption + p.saving,
                           1.025*p.assets + p.earnings - p.tax + p.pension)
```

`alive` indica la probabilidad de llegar a cada edad. Las demás columnas se condicionan a estar vivo a esa edad. `claim` mide las nuevas jubilaciones como proporción de **todos los sobrevivientes**. El denominador incluye a quienes ya se habían jubilado. `retired` incluye las jubilaciones del periodo. Como la supervivencia es común a todos los estados, la suma acumulada de las nuevas jubilaciones coincide con la fracción jubilada. La probabilidad de que un miembro de la cohorte inicial se jubile a los 65 es `p.alive.loc[65] * p.claim.loc[65]`.

Para ver el detalle, use `base.distribution[t, i, j]`. Los índices corresponden al periodo contado desde cero, al estado previo a la decisión y al nodo de activos. Los dos primeros estados identifican trabajadores de productividad baja y alta. Los cinco siguientes distinguen las edades de jubilación de 62 a 66. Un nuevo jubilado pasa al estado correspondiente en el periodo siguiente si sobrevive. `base.retired` registra la **decisión actual**. Al examinar las políticas excluya las celdas de relleno fuera de `base.valid_states`.

## 3. Aumentar la pensión base

Eleve la pensión anual de 0.30 a 0.34 sin cambiar la tasa de cotización ni los multiplicadores. Mida el trabajo esperado en años de tiempo completo y el saldo de cotizaciones menos pagos en unidades de bienes sin descontar por miembro de la cohorte inicial.

```python
def compare(n):
    def solve(benefit):
        return pm.load(path, params={"benefit": benefit, "nodes": n}).solve()
    old, new = solve(.30), solve(.34)
    for x in (old, new):
        q = x.profile()
        print(n, x.model.pension[0], {
            "retired_65": round(q.retired.loc[65], 5),
            "assets_62": round(q.assets.loc[62], 5),
            "work_years": round(q.alive @ q.hours, 5),
            "balance": round(q.alive @ q.balance, 5),
        })
    print(n, "CEV (%)", round(100*old.consumption_equivalent(new), 5))

for n in (61, 121, 241):
    compare(n)
```

Con 121 nodos, la proporción jubilada a los 65 años pasa de **35.77% a 56.85%**. El trabajo esperado cae de 5.697 a 5.458 años completos. El saldo fiscal baja de −0.877 a −1.162. La variación equivalente del consumo es aproximadamente +3.88%. Se multiplica el consumo en cada estado del escenario base por el mismo factor, manteniendo las horas y las decisiones de jubilación del escenario base, hasta igualar la utilidad esperada de la reforma al entrar. Esta ganancia privada excluye el costo de financiar el déficit adicional.

Con 241 nodos, la proporción jubilada del escenario base alcanza 36.58%, mientras que la variación equivalente sigue redondeándose a +3.88%. Las decisiones discretas pueden ser más sensibles al espaciamiento de la malla que el bienestar. Las cifras también dependen del horizonte, en particular de la última edad impuesta.

Grafique la jubilación y la riqueza. El ahorro puede cambiar antes de la primera edad de jubilación posible.

```python
import matplotlib.pyplot as plt

alternative = pm.load(path, params={"benefit": .34}).solve().profile()
fig, axes = plt.subplots(1, 2, figsize=(8, 3), layout="constrained")
for frame, label in ((p, "b = 0.30"), (alternative, "b = 0.34")):
    axes[0].step(frame.index, frame.retired, where="post", label=label)
    axes[1].plot(frame.index, frame.assets, marker=".", label=label)
for ax, title in zip(axes, ("Fracción jubilada", "Activos al inicio")):
    ax.axvline(62, color="0.5", ls=":")
    ax.set(xlabel="Edad", title=title)
axes[0].legend()
plt.show()
```

## 4. Detectar un límite numérico que restringe las decisiones

```python
narrow = pm.load(path, params={"nodes": 31, "ceiling": .1}).solve(strict=False)
report = narrow.validate()
print([c for c in report.checks if c.status == "fail"])
assert any(c.code == "upper_mass" and c.status == "fail" for c in report.checks)
```

Por defecto, el método rechaza una solución si la proporción que elige el nodo superior supera \(10^{-6}\). Amplíe el intervalo y luego refine la malla. La comprobación de Bellman establece la optimalidad **en la malla elegida**. Podría haber mejoras entre nodos.

Para adaptar el modelo, declare un bloque `lifecycle` con los campos del ejemplo. `wage`, `gross_return`, `efficiency`, `tax` y `pension` admiten escalares o perfiles completos por edad. Use un multiplicador positivo por edad de jubilación posible y una malla estrictamente creciente desde cero que incluya `initial_assets`. La pensión debe ser positiva desde la primera edad de jubilación. Solo pueden modificarse los parámetros declarados. Para leer texto en memoria, importe `load_lifecycle` de `puremacro.dp` y llame a `load_lifecycle(text)`. Para estudiar precios endógenos y financiamiento entre generaciones consulte la [guía de generaciones traslapadas](olg_reform.md).
