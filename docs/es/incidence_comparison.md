> 🇬🇧 [English](../incidence_comparison.md) · 🇪🇸 Español

# ¿Cae el consumo tras una sorpresa monetaria? ¿El de quién?

[Descargar el cuaderno](tutorials/incidence_comparison.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

Podemos estudiar la primera pregunta con datos trimestrales de Estados Unidos. Para la segunda, podemos medir cómo se distribuye el gasto, pero estas encuestas no permiten identificar una respuesta trimestral por familia. Analice primero cada fuente por separado y después abra el modelo HANK.

En el entorno del cuaderno ejecute `python -m pip install -e . matplotlib` desde la raíz de la versión de desarrollo. Los ejemplos usan agregados incluidos en el paquete y funcionan sin conexión.

## 1. Defina la sorpresa antes de estimar la respuesta

Use las [sorpresas de política monetaria de la Reserva Federal de San Francisco](https://www.frbsf.org/research-and-insights/data-and-indicators/monetary-policy-surprises/). El índice de futuros se expresa en la escala del cuarto contrato de eurodólares. Una sorpresa positiva de 10 puntos base equivale aquí a un aumento de 0.10 puntos porcentuales del índice. El cambio de la tasa objetivo puede ser distinto.

Sumamos tres meses completos de la hoja `Monthly (update 2023)`. Conservamos el cero mensual publicado para septiembre de 2001 y excluimos el primer trimestre incompleto de 1988. No rellenamos meses ni sumamos residuos por reunión para reconstruir el residuo mensual. Vinculamos los 127 trimestres hasta 2019Q4 con el gasto real de consumo personal (PCE) de la [Reserva Federal de Filadelfia](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/rcon). Cada columna utiliza una sola edición de los datos. El análisis es retrospectivo.

```python
from puremacro.models.observed_consumption import (
    consumption_history, consumption_projection, scf_profile, hank_profile,
)

data = consumption_history()
print(data.iloc[[0, -1]])
print(data.attrs["sources"])
adjusted = consumption_projection()
print(adjusted.summary())
adjusted.plot(lang="es")
```

Para cada horizonte \(h\) estime una regresión de \(100\log(C_{t+h}/C_{t-1})\) sobre una constante, la sorpresa trimestral contemporánea y cuatro rezagos tanto de la sorpresa como del crecimiento del consumo real. Multiplique el coeficiente de la sorpresa por 0.10. El horizonte cuenta los trimestres posteriores al impacto, por lo que \(h=4\) abarca cinco tasas de crecimiento. El nivel de 1988Q1 permite calcular la primera tasa. Con cuatro rezagos, el primer origen es 1989Q2. El último para \(h=4\) es 2018Q4.

## 2. Cambie un supuesto a la vez

```python
for label, options in [
    ("MPS_ORTH", {}), ("MPS", {"measure": "raw"}),
    ("RCON20Q1", {"vintage": "2020Q1"}),
    ("1994Q1", {"start": "1994Q1"}), ("p=2", {"lags": 2}),
]:
    fit = consumption_projection(horizons=[4], **options)
    print(label, fit.estimates.loc[4, ["response", "lower", "upper", "n"]].to_dict())

print(adjusted.omit_year.loc[4].dropna().agg(["min", "max"]))
assert adjusted.estimates.loc[4, "n"] == 119
```

| Sorpresa | Edición del PCE | Respuesta en h = 4 | Intervalo puntual del 95% |
|---|---|---:|---:|
| Ortogonalizada | 2024Q1 | −0.460 | [−0.784, −0.135] |
| Original | 2024Q1 | −0.042 | [−0.298, 0.214] |

Los coeficientes miden cambios acumulados en 100 veces el logaritmo del PCE real. Los intervalos normales puntuales usan una matriz de covarianza HAC de Bartlett con \(h+1\) rezagos y sin ajuste por grados de libertad. Omiten la incertidumbre por selección de especificaciones y por estimación de las sorpresas. La ortogonalización publicada filtra el componente predecible con información previa al anuncio. Con la serie original, la estimación se acerca a cero. Ninguna regresión establece causalidad. Comparar los intervalos tampoco prueba que los coeficientes sean distintos.

Al excluir un año de orígenes a la vez, el resultado ajustado varía entre −0.526 y −0.369 aproximadamente. Los rezagos y las variables dependientes aún pueden incluir el año omitido. El rango mide sensibilidad a fechas influyentes. Pruebe excluir los primeros años o cambiar la edición del PCE. ¿Qué cambio pesa más?

## 3. ¿Quién tiene saldos en cuentas de cheques y quién compra alimentos?

La [Encuesta de Finanzas de los Consumidores](https://www.federalreserve.gov/econres/scfindex.htm) aporta siete cortes transversales trienales de 2004 a 2022. Ordene a las familias de cada año por su saldo bruto en cuentas de cheques. Cada quintil contiene el 20% del peso retenido. Divida proporcionalmente los empates en las fronteras. Compare la participación de cada grupo en los saldos totales y en el gasto anualizado en alimentos para el hogar.

```python
profiles = scf_profile()
print(profiles.groupby(level="year").first()[
    ["households", "retained", "retained_weight", "zero_checking_share"]
])
survey = scf_profile(2022)
print(100 * survey[["mass", "checking_share", "food_share"]])
print(survey[["mean_food", "mean_checking", "effective_n"]])
```

Las dos primeras columnas del cuadro por año son conteos. De 38,053 observaciones familiares, 21,516 cumplen los criterios. En 2022 las 2,518 familias retenidas representan el 58.39% del peso total. Es un grupo seleccionado. Dentro del grupo, el quintil superior concentra el 85.07% de los saldos y el 25.76% del gasto en alimentos para el hogar. Al inferior le corresponden el 0.11% y el 17.02%, respectivamente.

- Siga el [manual de la encuesta](https://www.federalreserve.gov/econres/files/codebk2022.txt). Cuente una vez a cada familia. Exija respuestas directas (`J=0`) que coincidan en las cinco copias públicas. Admita saltos documentados y familias que declaran no tener cuentas. Excluya montos imputados y listas incompletas. Los datos públicos conservan el redondeo por confidencialidad.
- Promedie los cinco ponderadores `X42001`. Anualice `X3024` con `X3025`. Sume los saldos declarados e incluya el total restante después de las primeras seis cuentas. Las medias se expresan en dólares corrientes del año. El tamaño efectivo de Kish mide la concentración de los pesos. El cálculo de errores estándar requiere el diseño de la encuesta.
- El saldo es un acervo que excluye otras formas de ahorro y las deudas. Los alimentos para el hogar son un flujo de gasto parcial. La posición de cada familia puede responder a las condiciones económicas.

## 4. ¿Qué aporta HANK?

Integre las políticas de consumo con respecto a la distribución invariante del modelo HANK de un activo. La calibración fija como objetivos los bonos agregados y el trabajo efectivo. No se ajustó a las participaciones de la encuesta. Refine la malla de activos para evaluar el error numérico.

```python
coarse = hank_profile(n_a=160)
fine = hank_profile(n_a=320)
print(100 * fine)
print(100 * (fine - coarse).abs().max())
print(fine.attrs["diagnostics"])
assert (fine.sum() - 1).abs().max() < 1e-9
```

En la solución más fina, el quintil superior de riqueza del modelo posee cerca del 67.3% del activo y consume el 28.5% del bien compuesto. La encuesta ordena por cuentas de cheques y mide alimentos para el hogar. Restar las participaciones confundiría el ajuste del modelo con las diferencias de medición.

**Ejercicio.** Repita el cálculo de ambas participaciones en 2007 y 2019. Examine los cambios del peso retenido y de los saldos nulos. Para medir una respuesta distributiva trimestral harían falta datos de gasto a esa frecuencia, una medida de liquidez anterior a cada sorpresa y una relación defendible entre la sorpresa de mercado y la innovación monetaria del modelo. Repetir los datos de una encuesta en varios trimestres no aporta esas observaciones.

## Reproduzca los insumos

`data.attrs["sources"]` y `profiles.attrs["sources"]` contienen enlaces y huellas digitales. Guarde los libros de cálculo, los archivos completos de Stata y los manuales correspondientes en `RAW`. Con `openpyxl` instalado ejecute `python tools/reference_validation/observed_macro.py RAW OUT` y compare los dos archivos con `puremacro/models/_observed`. Ejecute `python tools/reference_validation/observed_scf.py --raw RAW --check-incidence` para verificar el cuadro y sus ponderadores. Una descarga posterior puede tener otra huella. Regístrela como una edición nueva.
