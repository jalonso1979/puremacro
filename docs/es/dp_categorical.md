> 🇬🇧 [English](../dp_categorical.md) · 🇪🇸 Español

# 4. ¿Cómo cambian las perspectivas laborales con la capacitación y el ahorro?

[Descargar el cuaderno](tutorials/dp_categorical.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

Una persona puede pagar por capacitarse hoy y decidir cuánto esfuerzo dedicar a la búsqueda de empleo. Ninguna acción garantiza conseguirlo. Empezaremos con tres estados laborales y después añadiremos ahorro y una vida laboral finita. Ejecute los bloques de Python en orden. Los parámetros son ilustrativos.

## 1. ¿Quién decide qué y cuándo?

Al comienzo de cada periodo la persona observa su estado `g`, desempleo (0), empleo básico (1) o empleo calificado (2). La capacitación `d` es binaria. El esfuerzo de búsqueda `e` está entre cero y uno. El estado siguiente se sortea **después** de elegir. Esta es la parte central del [archivo de programación dinámica](dp_modfiles.md).

```text
state grade = [0,1,2];
discrete train = [0,1];
continuous search = [0,1];
...
transitions;
    grade(+1) ~ categorical([p0, 1-p0-p2, p2]);
end;
```

La lista sigue el orden de la malla declarada. Se maximiza el ingreso actual menos la cuota y el costo del esfuerzo más el valor descontado de todos los resultados posibles. Si `f` es la cuota y `k` el coeficiente del costo del esfuerzo, la ecuación de Bellman es

\[
 V(g) = \max_{d,e}\left\{y_g-fd-\tfrac{k}{2}e^2+
 \beta\sum_{j=0}^2 P_j(g,d,e)V(j)\right\}.
\]

```python
from importlib.resources import files

import numpy as np
from puremacro import dp

models = files("puremacro.dp").joinpath("_examples")
source = models.joinpath("training.mod").read_text()
print(source)
print(dp.explain_mod(source))
s = dp.solve_mod(source)
for name in ("train", "search"):
    print(name, s.policy(name)[:, 0].round(4))
print(s.aggregates)
```

Las personas desempleadas se capacitan y buscan con intensidad 0.519. Quienes tienen empleo básico se capacitan y buscan menos (0.129). Quienes ya tienen un empleo calificado no pueden capacitarse y su transición es independiente de la búsqueda. El esfuerzo no les reportaría beneficios. La última columna corresponde al único estado exógeno.

## 2. Compruebe la decisión económica de forma independiente

Para una persona desempleada, una unidad adicional de esfuerzo cambia las tres probabilidades en (−0.50, 0.47, 0.03). El valor esperado de continuación es lineal en el esfuerzo. Divida la ganancia marginal entre el coeficiente de costo y limite el resultado al intervalo admisible. Después compruebe la distribución estacionaria con la matriz de transición elegida.

```python
v = s.V[:, 0]
effort = np.clip(.94 * (np.array([-.50, .47, .03]) @ v) / 1.2, 0, 1)
np.testing.assert_allclose(s.policy("search")[0, 0], effort, atol=1e-7)
P = s.raw.transition.toarray()
mu = s.distribution[:, 0]
print(P.round(4), mu.round(4), sep="\n")
np.testing.assert_allclose(P.sum(axis=1), 1.)
np.testing.assert_allclose(mu @ P, mu, atol=1e-10)
np.testing.assert_allclose(s.policy("grade(+1)^2")[:, 0], P @ [0, 1, 4])
print(s.raw.bellman_residual)
```

La última expresión promedia el **cuadrado de cada resultado**. En cambio, cada persona simulada obtiene un estado concreto. La frecuencia empírica debería acercarse al desempleo del modelo, 15.17%. La identidad que vincula el estado sorteado con la observación de mañana debe cumplirse en cada trayectoria.

```python
panel = s.simulate(10000, periods=12, seed=86, record=["grade", "grade(+1)"])
np.testing.assert_array_equal(panel["grade(+1)"][:, :-1], panel["grade"][:, 1:])
print(np.mean(panel["grade"] == 0), mu[0])
```

## 3. Aumente la cuota e interprete el resultado

```python
for fee in (.19, .35, .50):
    run = dp.solve_mod(source, params={"fee": fee})
    a = run.aggregates
    print(f"{fee:.2f}", run.policy("train")[:, 0].astype(int),
          f"{a['unemployment']:.2%}", f"{a['mobility']:.2%}")
```

Con una cuota de 0.35 las personas desempleadas dejan de capacitarse. El desempleo sube de 15.17% a 17.50%, pero la movilidad ascendente agregada aumenta de 15.54% a 16.17%. ¿Por qué? Ahora más personas empiezan por debajo del estado máximo y pueden ascender. El flujo agregado puede subir aunque empeoren las oportunidades individuales. Compare `run.raw.transition.toarray()[0]` y `P[0]` en cada caso.

## 4. Añada ahorro y seis periodos de trabajo

Ahora el hogar elige los activos del periodo siguiente en una malla y la búsqueda continua antes de conocer su empleo futuro. La probabilidad de encontrar empleo es `0.15 + 0.60 * search`. El consumo debe ser positivo. El hogar comienza sin empleo ni activos. En el último periodo la supervivencia es cero y no hay legado, por lo que buscar no aporta beneficios.

```python
import matplotlib.pyplot as plt

life = models.joinpath("job_savings.mod").read_text()
print(life)
low = dp.solve_mod(life)
high = dp.solve_mod(life, params={"benefit": .80})
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for run, label, color in [(low, "0.55", "#006c72"), (high, "0.80", "#b54a21")]:
    ax.plot(range(1, 7), 100 * run.mean("job"), "o-", color=color, label=label)
    print(label, run.policy("search")[0, 0, 0], run.mean("job")[1])
    np.testing.assert_allclose(run.policy("search")[-1], 0, atol=1e-7)
ax.set(xlabel="Periodo", ylabel="Personas con empleo (%)", ylim=(0, 100))
ax.legend(title="Prestación", frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
plt.show()
```

Con una prestación mayor, la búsqueda inicial baja de 0.682 a 0.402 y el empleo en el segundo periodo cae de 55.89% a 39.12%. Aquí los salarios y el financiamiento se mantienen fijos. El [experimento de pensiones](olg_reform.md) permite que se ajusten los impuestos y los precios de los factores.

**Ejercicio**. ¿Puede concluir que los hogares no ahorran antes del quinto periodo? Reduzca a la mitad la distancia entre los puntos y compare las medias de la misma cohorte.

```python
fine = dp.solve_mod(life, params={"nodes": 41})
print(np.column_stack([low.mean("assets"), fine.mean("assets")]).round(4))
assert low.mean("assets")[2] == 0 and fine.mean("assets")[2] > .04
```

Los activos medios del tercer periodo son 0.042 en la malla más fina. La malla gruesa ocultaba pequeños ahorros positivos. Refine de nuevo antes de presentar una conclusión cuantitativa.

## Alcance y errores frecuentes

- Use `categorical` para todos los sorteos controlados del mismo modelo. Los sorteos son independientes condicionalmente al estado y la acción actuales. Para resultados correlacionados, use un solo estado conjunto. Cada fila requiere una probabilidad no negativa por nivel y debe sumar uno.
- El pago y las restricciones pueden depender del ahorro elegido. No pueden observar el sorteo futuro. La factibilidad discreta debe ser independiente del control continuo. Defina pagos y probabilidades válidos en todo su intervalo.
- El algoritmo compara exhaustivamente las acciones en la malla. Admite un control continuo acotado y usa la sección áurea en cada rama. Compruebe la unimodalidad. Un residuo pequeño no certifica el máximo global de un objetivo multimodal.
- Use `vfi` o `policy_iteration` con NumPy para problemas estacionarios y `vfi` para inducción hacia atrás. La matriz de la política es dispersa. La tabla de acciones crece con los estados, choques, decisiones y resultados conjuntos. Empiece con un modelo pequeño. La [lección de sensibilidad](dp_sensitivity.md) explica cuándo son válidas las derivadas locales.
