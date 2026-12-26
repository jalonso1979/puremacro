> 🇬🇧 [English](../monetary_events.md) · 🇪🇸 Español

# ¿Cambia la respuesta del consumo cuando también sube la bolsa?

[Descargar el cuaderno](tutorials/monetary_events.ipynb) · [Guía de modelos dinámicos](dynamic_models.md)

Si suben las tasas esperadas, una caída y un alza de la bolsa sugieren interpretaciones distintas. ¿Responde de manera diferente el consumo real de Estados Unidos? Estime la diferencia y su incertidumbre con movimientos observados de los mercados y del gasto. Ejecute `python -m pip install -e . matplotlib` en la raíz de la versión de desarrollo. El cuaderno funciona sin conexión.

## 1. Elija la ventana antes de observar la respuesta

La [Reserva Federal de San Francisco](https://www.frbsf.org/research-and-insights/data-and-indicators/us-monetary-policy-event-study-database/) publica factores separados para comunicados, conferencias de prensa, eventos monetarios completos y minutas. La edición del 18 de diciembre de 2026 contiene 281 comunicados, 97 conferencias, 281 ventanas combinadas y 176 publicaciones de minutas. Elija una sola ventana. Sumar el comunicado y el evento completo contaría dos veces parte de las noticias.

[Acosta, Ajello, Bauer, Loria y Miranda-Agrippino (2025)](https://www.frbsf.org/wp-content/uploads/wp2025-30.pdf) resumen los cambios intradía en las tasas de futuros mediante un componente principal escalado con cambios diarios del rendimiento del Tesoro a un año. Aquí +10 puntos base equivalen a +0.10 puntos porcentuales en esa escala. El [ejercicio anterior](incidence_comparison.md) usa otro índice, escala, calendario y muestra.

```python
from puremacro.hfi import usmpd_events, quarterly_surprises
from puremacro.models.observed_consumption import event_consumption_projection

events = usmpd_events("combined")
print(events.attrs["source"]["windows"])
print(events.loc["2008-01", ["surprise_pp", "sp500_sign", "unclassified"]])
print(quarterly_surprises().loc["2008Q1"])
assert events.unclassified.sum() == 21
```

En 17 eventos combinados falta el rendimiento del S&P 500 y en cuatro es exactamente cero. Esos eventos conservan el cambio observado en `unclassified_pp`. Revise `unclassified_count` incluso cuando la suma sea cero. No se sustituye el índice bursátil por sus futuros. La clasificación por signos es descriptiva. Por sí sola no identifica qué información reveló el banco central.

## 2. Separe los eventos antes de sumar por trimestre

Aplique la regla de [Jarociński y Karadi (2020)](https://www.aeaweb.org/articles?id=10.1257/mac.20180090) a cada anuncio. Signos opuestos sugieren noticias de política monetaria. Signos iguales y distintos de cero sugieren información sobre la economía. Un trimestre puede incluir ambos tipos. Comparar los signos de los totales trimestrales perdería esa distinción.

```python
import numpy as np

meetings = usmpd_events(scheduled_only=True).loc["1996":"2019"]
quarterly = quarterly_surprises(scheduled_only=True).loc["1996Q1":"2019Q4"]
assert not quarterly.unclassified_count.any()
assert len(meetings) == 192 and len(quarterly) == 96
np.testing.assert_allclose(quarterly.surprise_pp,
                           quarterly.opposite_pp + quarterly.same_pp, atol=1e-14)
print(meetings[["opposite_pp", "same_pp"]].ne(0).sum())
print(quarterly.event_count.value_counts().sort_index())
```

Comience en 1996Q1 para contar con rendimientos bursátiles y termine en 2019Q4 para usar los [datos de consumo real](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/rcon) anteriores a la pandemia. Restrinja el ejercicio a reuniones programadas. Esto excluye las reuniones de emergencia incluso cuando hay datos bursátiles. La muestra contiene 122 eventos de signos opuestos y 70 de signos iguales. La proyección rechaza los trimestres faltantes y los eventos sin clasificar.

## 3. Estime directamente la diferencia

En cada horizonte \(h\) estime una regresión de \(100\log(C_{t+h}/C_{t-1})\) sobre ambos componentes contemporáneos, una constante y cuatro rezagos del crecimiento y de la sorpresa total. La regresión agrupada restringe ambas pendientes a ser iguales. Para una sorpresa de 10 puntos base, el contraste es \(0.10(\hat\beta_o-\hat\beta_s)\). Su varianza es \(0.01(V_{oo}+V_{ss}-2V_{os})\), con la matriz HAC conjunta de Bartlett, \(h+1\) rezagos y sin ajuste por grados de libertad.

```python
import matplotlib.pyplot as plt

result = event_consumption_projection()
print(result.loc[4].round(4))
contrast = result.xs("difference", level="term")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.axhline(0, color="0.4")
ax.errorbar(contrast.index, contrast.response, yerr=contrast.upper-contrast.response,
            fmt="o", color="#0c6558", capsize=4)
ax.set(xlabel="Trimestres desde el anuncio", ylabel="100 × Δ log PCE",
       title="Signos opuestos menos iguales, intervalos puntuales del 95%")
plt.show()

for option in ({"window": "statement"}, {"vintage": "2020Q1"}, {"lags": 2}):
    alt = event_consumption_projection(horizons=[4], **option)
    print(option, alt.loc[(4, "difference"), ["response", "se", "n"]].to_dict())
```

Con la edición 2024Q1 del PCE quedan 88 orígenes para \(h=4\). Las estimaciones son +0.456 y +0.478 puntos logarítmicos por cien. La diferencia es **−0.022** y el intervalo del 95% es **[−1.522, 1.478]**. La muestra permite diferencias económicamente importantes en ambas direcciones. El intervalo recoge la incertidumbre de la regresión para un solo horizonte y trata los factores de la edición completa como fijos.

**Ejercicio.** ¿Pesa más el cambio de ventana o el cambio de edición del PCE? Compare el comunicado y el evento completo en las mismas fechas. Un contraste pequeño por sí solo no demuestra que los mecanismos coincidan.

## Compruebe los datos

Las direcciones y huellas digitales están en `events.attrs["source"]`. Con `openpyxl` instalado, guarde el libro original y el ZIP en `RAW` y ejecute `python tools/reference_validation/observed_usmpd.py RAW`. El programa recalcula los cuatro factores y contrasta cada evento con la serie publicada. Las fechas sin cambio del rendimiento a un año solo se excluyen de la regresión de escala. Los factores originales cubren también esas reuniones.
