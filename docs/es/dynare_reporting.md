> 🇬🇧 [English](../dynare_reporting.md) · 🇪🇸 Español

# Verifique la respuesta al impulso antes de compartir el informe

[Descargar el cuaderno](tutorials/dynare_reporting.ipynb)

Un choque eleva la productividad en el trimestre inicial. ¿Cuánto queda del aumento al cabo de un año? Con la versión 7.4.0 de PureMacro se pueden llevar las fechas, la gráfica y el cuadro de un archivo de Dynare a Python. La curva es una predicción del modelo y no requiere observaciones históricas.

## Parta de una respuesta que pueda verificar

Suponga que el logaritmo de la productividad sigue un AR(1) con persistencia de 0.8. Un choque de una desviación estándar aumenta la productividad en 0.01 puntos logarítmicos. Tres trimestres después el efecto debe ser de 0.00512. Ejecute el archivo con `pm.dynare` y contraste esta predicción con el cuadro.

La respuesta en el horizonte \(h\) es \(0.01(0.8)^h\), con \(h=0\) al momento del impacto.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import puremacro as pm

folder = TemporaryDirectory()
source = Path(folder.name) / "productivity.mod"
source.write_text("""
var a;
varexo e;
parameters rho;
rho = 0.8;
model(linear);
  a = rho*a(-1) + e;
end;
shocks;
  var e; stderr 0.01;
end;
stoch_simul(order=1, irf=12) a;
send_irfs_to_workspace;
s = dseries();
s = [s dseries(a_e, 2025Q1, 'productivity')];
r = report();
r = r.addPage('title', 'Productivity');
r = r.addSection('cols', 1);
r = r.addGraph('data', s.productivity, 'title', 'a', ...
               'showZeroLine', true, 'yTickLabelPrecision', 4);
r = r.addTable('range', 2025Q1:2025Q4, 'precision', 5);
r = r.addSeries('data', s.productivity);
r.write();
r.compile();
""", encoding="utf-8")

inspection = pm.dynare.inspect(source)
assert inspection.exit_code == 0, inspection.suggestions()
result = pm.dynare(source)
table = result.report.tables[0]
print(table)
np.testing.assert_allclose(table.productivity, 0.01 * 0.8**np.arange(4))
```

El último renglón de 2025 corresponde a **tres** trimestres después del impacto. Para obtener el efecto al cabo de cuatro trimestres, consulte `result.report.series["s.productivity"].iloc[4]`. Es 0.004096. El cuadro conserva la precisión numérica aunque el PDF redondee las cifras.

## Guarde el informe

Las instrucciones `write()` y `compile()` producen el PDF en memoria. El usuario elige la ruta desde Python. Para conservar el archivo, elija una ruta permanente antes de que la última celda borre la carpeta temporal.

```python
pdf = Path(folder.name) / "productivity.pdf"
result.report.save(pdf)
assert pdf.read_bytes().startswith(b"%PDF-")
print(result.report.pages, len(result.report.series["s.productivity"]))
```

La orden `puremacro-dynare execute productivity.mod --outdir results` exporta el PDF y un CSV por cuadro. La gramática admite series trimestrales con nombre, títulos, secciones de gráficas y cuadros, espacio vertical, intervalos de fechas y precisión de las cifras. PureMacro usa Matplotlib. No ejecuta TeX ni métodos arbitrarios y no crea un espacio de trabajo de MATLAB. La inspección rechaza las opciones sin soporte y los nombres ambiguos.

## Separe el modelo de la solicitud de una muestra

El siguiente archivo pide 500 periodos. Solicite de forma explícita la respuesta teórica. El programa omite la instrucción que generaría la muestra.

```python
request = Path(folder.name) / "sample.mod"
request.write_text(source.read_text().split("stoch_simul")[0] +
                   "stoch_simul(order=1, periods=500, irf=12) a;")
study = pm.dynare.theoretical(request)
assert study.requested_periods == 500
np.testing.assert_allclose(study.irfs["a_e"], result.report.series["s.productivity"])
print(study.omissions)
folder.cleanup()
```

`pm.dynare.theoretical(path)` lee la estructura hasta el primer `stoch_simul` y aplica el orden declarado. Use `order=1` para pedir respuestas lineales. Si el archivo indica un horizonte de cero, se usan 40 periodos. Consulte `omissions` y `requested_periods`. El cálculo omite las instrucciones posteriores de estimación y gráficas y el código del entorno externo. Una raíz unitaria puede permitir una trayectoria de respuesta aunque no existan momentos incondicionales.

## Compruebe el ejemplo original de Dynare

Ejecute `pm.dynare("dynare-7.2/examples/reporting/collard_2001_reporting.mod")` con los [ejemplos originales de Dynare 7.2](https://www.dynare.org/release/source/dynare-7.2.tar.xz). Cada página contiene seis gráficas y un cuadro de nueve trimestres. Como el impacto ocurre en 2014T3, el índice 30 corresponde a 2022T1. Conserve el orden de declaración de los choques al factorizar la matriz de covarianzas.

En segundo orden importa la convención. PureMacro evalúa la regla de decisión con poda para un solo impulso y resta la trayectoria sin choques. Por lo general, Dynare promedia las respuestas de orden superior sobre historias aleatorias. Para comparar ambos programas en las mismas condiciones, `tools/reference_validation/compare_dynare_theoretical.py` evalúa la regla de Dynare con poda y la misma trayectoria de referencia determinista. La diferencia máxima absoluta entre las 108 celdas de los cuadros fue inferior a `7e-15`. La comparación evalúa las cifras. El diseño del PDF puede diferir del informe en TeX.

Consulte [los archivos originales](dynare_examples.md) para estudiar estimación, costos de ajuste, política de Ramsey y hogares heterogéneos.
