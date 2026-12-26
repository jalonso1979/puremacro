> 🇬🇧 [English](../dynare_trends.md) · 🇪🇸 Español

# Acumulación de capital con una tendencia tecnológica

[Descargar el cuaderno](tutorials/dynare_trends.ipynb) · [Modelos dinámicos](dynamic_models.md)

Una empresa conserva el 90 por ciento de su capital e invierte una unidad de tecnología corriente en cada periodo. Si se acelera el crecimiento de la tecnología, ¿aumenta o disminuye el capital por unidad de tecnología? Ejecute un modelo de Dynare escrito en niveles y verifique el resultado analíticamente. El ejercicio utiliza el estado estacionario determinista y las respuestas al impulso. No requiere observaciones.

## 1. Conserve las ecuaciones en niveles

El [manual de Dynare](https://www.dynare.org/manual/the-model-file.html) define `trend_var(growth_factor=g) A` con \(g_t=A_t/A_{t-1}\). La declaración `var(deflator=A) k` expresa el capital en unidades de tecnología corriente. El archivo conserva la ecuación \(K_t=0.9K_{t-1}+A_t\). La variable estacionaria `ratio` permite verificar el cálculo.

```python
from importlib.resources import files
import numpy as np
import puremacro as pm

source = files("puremacro.dsge").joinpath("_references/trend_growth.mod")
print(source.read_text(encoding="utf8"))
report = pm.dynare.inspect(source)
assert report.exit_code == 0, report.summary()
run = pm.dynare(source)
assert run.check.is_determinate
print(run.steady)
```

El resultado `k` representa \(k_t=K_t/A_t\). Al dividir el capital heredado entre la tecnología de hoy obtenemos \(k_{t-1}/g_t\). La ecuación estacionaria es \(k_t=0.9k_{t-1}/g_t+1\). Con un crecimiento de 2 por ciento, el capital por unidad de tecnología es \(1/(1-0.9/1.02)=8.5\). Éstas son también las unidades que corresponden a las asignaciones del bloque `steady_state_model`.

## 2. Verifique la respuesta de impacto

La innovación aumenta el factor bruto de crecimiento en 0.01. El aumento del denominador diluye el capital heredado. La respuesta de impacto de primer orden es \(-0.9\bar k\,0.01/\bar g^2\). La siguiente celda reconstruye cada fecha de la respuesta a partir de la recursión linealizada. PureMacro asigna el índice cero al impacto.

```python
g = 1.02
k = 1 / (1 - .9/g)
irfs = run.stoch_simul.irfs
np.testing.assert_allclose(run.steady[["k", "ratio"]], k)
response = []
previous = 0.
for h in range(len(irfs["k_e"])):
    previous = (.9/g)*previous - (.9*k/g**2)*.01*.6**h
    response.append(previous)
np.testing.assert_allclose(irfs["k_e"], response, atol=1e-12)
np.testing.assert_allclose(irfs["ratio_e"], response, atol=1e-12)
print(irfs["k_e"].round(6))
```

La respuesta de impacto es aproximadamente −0.07353. ¿Es compatible la caída del capital por unidad de tecnología con un aumento del capital en niveles? Según la ley de movimiento en niveles, una innovación tecnológica positiva eleva la inversión corriente. El capital por unidad de tecnología disminuye porque el capital heredado se divide entre un denominador mayor.

## 3. Cambie el crecimiento sin reescribir el modelo

```python
faster = pm.dynare(source, params={"gross": 1.04})
np.testing.assert_allclose(faster.steady.k, 1/(1-.9/1.04))
assert faster.steady.k < run.steady.k
print(faster.steady)
```

Para ejecutar el archivo original `schorfheide_2000_nonstationary.mod` de Dynare 7.2, pase su ruta a `pm.dynare`. El deflactor de los precios es `M(-1)/A`. Al normalizar en uno los niveles corrientes de tecnología y dinero, el dinero de ayer se convierte en \(1/g^M_t\). El mismo deflactor adelantado un periodo se convierte en \(1/g^A_{t+1}\). Esta convención temporal se aplica también en las definiciones locales.

## 4. Revise los límites

- Declare los determinantes del crecimiento antes de la tendencia y cada tendencia antes de su deflactor. Use `log_trend_var(log_growth_factor=g) L` con `var(log_deflator=L) x` para una tendencia aditiva. Un rezago resta el crecimiento logarítmico corriente. Verifique las unidades del crecimiento y mantenga positivo el factor bruto.
- El lector comprueba que los factores de tendencia en las sumas coincidan y que las tendencias aditivas se cancelen. Admite productos, cocientes y potencias con exponentes polinómicos en los parámetros. Algunas identidades requieren una reformulación algebraica. Las expresiones de crecimiento admiten parámetros o variables estacionarias contemporáneas. Use `model;` sin `linear`, opciones combinadas `var(log,...)` ni objetivo del planificador. Se admiten hasta 64 adelantos o rezagos.
- Para un pago no lineal dentro de dos periodos, pronosticar cada factor por separado puede eliminar la covarianza condicional. PureMacro forma un pronóstico auxiliar de la expresión conjunta. Los nombres de las variables auxiliares pueden cambiar entre programas. Compare las variables económicas originales.
- El programa `tools/reference_validation/compare_dynare_trends.py` contrasta 770 valores del archivo original de Schorfheide con Dynare 7.2. Compara los niveles de equilibrio, las medias teóricas de segundo orden, la covarianza, las autocorrelaciones hasta el quinto rezago y la descomposición de varianza de largo plazo. La máxima diferencia absoluta fue inferior a `1.7e-12`. Se excluyen las respuestas al impulso de orden superior porque los métodos de promediación difieren.
