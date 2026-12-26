> 🇬🇧 [English](../dsge_band_variance.md) · 🇪🇸 Español

# ¿Qué choques explican el ciclo económico?

Un choque persistente puede dominar la variación de largo plazo, mientras
que uno transitorio explica la mayor parte de los ciclos cortos. Con
`band_variance_decomposition` se puede medir cuánto aporta cada choque
estructural a la **varianza estacionaria** de los ciclos de cierta duración.
La descomposición de la varianza del error de pronóstico (FEVD) responde
a otra pregunta sobre la incertidumbre a un horizonte dado.

## Un ejemplo trimestral

Suponga que el producto es la suma de un componente persistente de oferta
y un choque transitorio de demanda. La desviación estándar de la innovación
de oferta es la mitad de la de demanda. La calibración es ilustrativa.

```python
import numpy as np
from puremacro import dsge

model = dsge.load_mod("""
var output trend;
varexo supply demand;
model(linear);
    output = trend + demand;
    trend = 0.95 * trend(-1) + supply;
end;
shocks;
    var supply; stderr 0.5;
    var demand; stderr 1;
end;
""")

result = model.band_variance_decomposition()
print(result.shares.loc["output"].round(4))
print(result.band_share.loc["output"].round(4))

# Mostrar solo los ciclos que duran entre 6 y 32 trimestres.
cycle = dsge.band_variance_decomposition(model, {"cycle": (6, 32)})
print(cycle.to_frame().loc["output"])

# Verificar el denominador y la suma de todas las bandas.
np.testing.assert_allclose(cycle.total_variance["output"], 1 + 0.5**2 / (1 - 0.95**2))
np.testing.assert_allclose(result.band_variance.loc["output"].sum(),
                           cycle.total_variance["output"])
```

| Duración en trimestres | Oferta dentro de la banda | Demanda dentro de la banda | Banda en la varianza del producto |
|---|---:|---:|---:|
| 2–6 | 9.80% | 90.20% | 20.74% |
| 6–32 | 55.90% | 44.10% | 17.23% |
| 32–∞ | 97.17% | 2.83% | 62.03% |

La oferta explica **55.90% de la varianza del ciclo económico**. A su vez,
el ciclo explica **17.23% de la varianza del producto**. El producto de ambas
proporciones da la fracción de la varianza total del producto atribuible
a la oferta en esas frecuencias, alrededor de 9.63%.

## Cómo elegir los periodos e interpretar los resultados

- Los periodos se miden en unidades de tiempo del modelo. Con datos
  mensuales, `{"cycle": (18, 96)}` abarca el mismo intervalo de tiempo que
  6–32 trimestres. Los periodos empiezan en 2 y pueden llegar a `np.inf`.
  Las bandas pueden compartir extremos o dejar huecos. No pueden traslaparse.
- `contributions` presenta las varianzas en unidades del modelo al cuadrado.
  Las filas corresponden a variables y bandas, y las columnas a choques.
  La suma de cada fila da `band_variance`. Al dividir la fila por su suma
  se obtiene `shares`.
- `band_share` divide la varianza de cada banda por `total_variance`, que
  incluye **todas** las frecuencias aunque se omitan bandas. Las
  participaciones son fracciones. Si el denominador es cero, se devuelve
  NaN y se emite una advertencia. `to_frame()` da una fila por variable,
  banda y choque.
- Un modelo resuelto usa la matriz de covarianzas declarada o varianzas
  unitarias. Las reglas `DynareDR` por separado usan innovaciones unitarias
  y `SWResult` usa la calibración SW07. Con choques correlacionados se
  requiere una ortogonalización explícita. Usar `sigma=0.5` o
  `sigma={"supply": 0.5, "demand": 1}` sustituye la matriz por la de choques
  independientes con esas desviaciones estándar. El valor para nombres
  omitidos es 1.

## Convenciones temporales y comprobaciones numéricas

Si $x_{t+1}=Ax_t+Bu_t$ y $y_t=Cx_t+Du_t$, la matriz de transferencia es
$H(\omega)=C(e^{i\omega}I-A)^{-1}B+D$. En la convención de Klein, el estado
reportado está predeterminado. Dynare reporta el estado actualizado.
PureMacro usa los coeficientes del propio modelo, incluidos los efectos
contemporáneos sobre las variables de control. La contribución del choque
$j$ con desviación estándar $\sigma_j$ a la variable $i$ es

$$
\frac{\sigma_j^2}{\pi}
\int_{2\pi / P_{\max}}^{2\pi / P_{\min}}
|H_{ij}(\omega)|^2\,d\omega .
$$

Se utiliza una banda ideal bilateral, como en
`theoretical_moments(bandpass_filter=...)`. El campo `fevd` de esa función
sigue midiendo los errores de pronóstico sin filtrar. El filtro de
Baxter–King sobre una simulación finita aproxima la banda ideal.

El método requiere una solución estacionaria de primer orden. Se rechazan
raíces con módulo mayor o igual a $1-10^{-7}$. Las ecuaciones discretas de
Lyapunov dan los totales incondicionales. Para bandas parciales, la
integración de Gauss–Legendre divide el intervalo cerca de las raíces
persistentes reales o complejas. Se comparan los resultados de 64 y 128
nodos por subintervalo. Una partición completa debe recuperar la
contribución incondicional de cada choque. La tolerancia relativa es
$10^{-8}$ más un margen de redondeo de $10^{-13}$ veces la mayor
contribución incondicional de un choque a esa variable. Estas pruebas
numéricas no garantizan la precisión. Se produce un error si falla una
comprobación o se requieren más de 65 536 nodos por pasada de integración.

[Construcción y solución de un modelo DSGE](dsge_build.md)
