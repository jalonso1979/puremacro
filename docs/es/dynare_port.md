> 🇬🇧 [English](../dynare_port.md) · 🇪🇸 Español

# Cómo usar un archivo de Dynare en PureMacro

[Descargar el cuaderno](tutorials/dynare_port.ipynb) · [Modelos dinámicos](dynamic_models.md)

Un colega le envía un modelo de crecimiento escrito en Dynare. Usted quiere reproducir sus respuestas al impulso, entender el estado estacionario y ensayar un método global. Basta con una copia de las ecuaciones. Usaremos PureMacro 7.4.0 y el mismo archivo que generó los resultados de referencia en Dynare 7.2.

## 1. Abra el archivo original

Para estudiar su propio modelo, sustituya la asignación de `path` por `path = Path("mi_modelo.mod")`. Mantenga los archivos auxiliares en las carpetas originales. La lectura compila las ecuaciones. La llamada a `run()` ejecuta los comandos admitidos en el orden en que aparecen. PureMacro resuelve el modelo en Python. Puede hacer estos ejercicios sin instalar Dynare.

```python
from pathlib import Path
from importlib.resources import files
import numpy as np
import puremacro as pm
from puremacro.dsge import inspect_mod

refs = files("puremacro.dsge").joinpath("_references")
path = refs.joinpath("tagged_growth.mod")
report = inspect_mod(path, ordered=True)
print(report.summary())
assert report.exit_code == 0
model = pm.load(path)
run = model.run()
print(run.commands_executed)
print(run.steady)
print(run.stoch_simul.irfs["k_e"].head(8))
```

Use `inspect_mod` para los programas ordinarios de Dynare. El código 0 indica que el lector reconoce las instrucciones. El código 1 identifica asuntos pendientes, por ejemplo, la falta de datos. El código 2 indica que la inspección quedó incompleta. La [guía de compatibilidad](dsge_mod_inspection.md) explica cómo localizar y corregir los problemas. Para los programas lineales con una o dos restricciones, `pm.load` selecciona el [lector de OccBin](occbin_mod.md), que realiza sus propias verificaciones.

| Objetivo | Llamada | Resultado |
|---|---|---|
| Leer las ecuaciones | `pm.load(path)` | Conserva la calibración, las huellas de los archivos y las líneas de origen. |
| Ejecutar el programa | `model.run()` | Sigue el orden del archivo. Un comando incompatible impide ejecutar una secuencia incompleta. |
| Obtener una regla local | `model.solve(order=1)` | Resuelve el modelo con la calibración inicial y omite los comandos. |
| Cambiar un parámetro | `pm.load(path, params={"rho": .7})` | Sustituye el valor y vuelve a evaluar las fórmulas del estado estacionario. |
| Elegir una rama del preprocesador | `pm.load(path, defines={"CASE": 1})` | Define la macro antes de leer el modelo, como `-DCASE=1`. |
| Comparar métodos | `model.compare_methods(...)` | Mantiene fijas las coordenadas y la calibración. |

Las macros aceptan valores numéricos finitos o booleanos. Para `@#ifdef`, una macro con valor cero sigue definida. Omita la clave para elegir la otra rama. Vuelva a cargar el modelo después de editar cualquier archivo. Un cambio en el parámetro económico `rho` no puede sustituir una ecuación que el preprocesador ya seleccionó.

## 2. Identifique la ecuación que se resuelve

Este ejemplo sigue la [convención de Dynare](https://www.dynare.org/manual/the-model-file.html) para un estado estacionario parcialmente analítico.

```text
# share = alpha*beta;
[dynamic, name='Euler'] 1/c=share*y(+1)/(k*c(+1));
[static, name='steady saving'] k=share*y;
```

El hogar tiene utilidad logarítmica y el capital se deprecia por completo. En el estado estacionario el consumo es constante. Al multiplicar la ecuación de Euler por el consumo y el capital se obtiene `k = alpha*beta*y`. Esa expresión determina el ahorro estacionario. La ecuación dinámica rige las expectativas, las derivadas y las respuestas al impulso. La primera ecuación estática ocupa el lugar de la primera dinámica y así sucesivamente. Ambas versiones incluyen las ecuaciones sin etiqueta de sustitución.

```python
static = model.structure(static=True)
dynamic = model.structure(all_dates=True)
print(static.equations[1])
print(dynamic.equations[1])
print(dynamic.incidence(1))
print(static.blocks, dynamic.blocks)
assert static.equations[1].name == "steady saving"
assert dynamic.equations[1].name == "Euler"
assert dynamic.incidence(1).loc["Euler", "c"]
```

`model_info(incidence,block_dynamic)` agrupa las ecuaciones tomando en cuenta adelantos y rezagos después de asignar las variables contemporáneas. `block_static` elimina las diferencias de fecha y aplica las sustituciones. `model.structure()` agrupa únicamente las dependencias contemporáneas. PureMacro identifica los componentes fuertemente conexos. Dynare puede reunir varias ecuaciones recursivas consecutivas en un solo bloque. Por ello pueden cambiar el número y el orden de los bloques. Una asignación completa de variables no garantiza el rango numérico ni la determinación del equilibrio.

## 3. Verifique un punto fuera del equilibrio

En el estado estacionario, el producto y el ahorro satisfacen \(y=k^\alpha\) y \(k=\alpha\beta y\). Al combinarlos obtenemos la raíz positiva \(k=(\alpha\beta)^{1/(1-\alpha)}\).

En la conjetura inicial, el producto vale 0.6 y el capital 0.2. Con `alpha=.33` y `beta=.95` el residuo del ahorro debe ser `.2 - .33*.95*.6 = .0119`. En la solución ambos residuos son cero. Si sólo revisamos ese punto, podríamos pasar por alto el uso de la ecuación equivocada.

```python
before, after = [x.result for x in run.invocations if x.command == "resid"]
print(before, after)
np.testing.assert_allclose(before["Euler"], .0119, atol=1e-13)
assert after.abs().max() < 1e-12
assert run.check.is_determinate
assert run.model_diagnostics.static_rank == 4
np.testing.assert_allclose(run.steady.k, (.33*.95)**(1/(1-.33)), atol=1e-12, rtol=0)
```

Al igual que Dynare, `resid` usa la etiqueta dinámica cuando evalúa la sustitución estática. Para localizar la línea estática consulte `static.equations[1].line`. Antes de examinar las raíces, `check` verifica el punto de expansión en ambos sistemas. Hallar un estado estacionario no garantiza la unicidad de la solución.

## 4. Ensaye una política global sin modificar el original

La perturbación local utiliza las ecuaciones de Dynare. Una aproximación global requiere además las decisiones, la información disponible y los dominios. Especifíquelos en un archivo auxiliar `.pm`. Puede identificar una ecuación por su etiqueta entre comillas o por su posición en la lista dinámica, numerada desde uno. El archivo original sigue funcionando en Dynare.

```python
extended = pm.load(path, companion=refs.joinpath("projection_growth.pm"))
assert extended.source_hashes["model"] == model.source_hashes["model"]
solution = extended.solve(method="declared")
point = np.array([.18, .02])
saving = solution(point)[0]
exact = .33*.95*np.exp(point[1])*point[0]**.33
print(saving, exact)
assert solution.converged and abs(saving-exact) < 2e-6
```

Continúe con los [métodos no lineales](dsge_methods.md) para evaluar 195 estados y después [compare precisión y tiempo de cómputo](method_comparison.md). Para declarar el objetivo de un hogar, use el [lenguaje de Bellman de PureMacro](dp_unified.md) en un archivo aparte. Dynare no tiene que interpretar estas extensiones.

### Verifique el orden de los choques y el horizonte

Con innovaciones correlacionadas, `stoch_simul(order=1)` toma cada impulso de una columna del factor inferior de Cholesky de la matriz de covarianzas, en el orden de `varexo`. Si `e_m` y `e_h` tienen desviaciones estándar de 0.007 y correlación de 0.66, el primer impulso mueve la productividad de mercado en 0.007 y la del hogar en 0.00462. El segundo mueve la del hogar en \(0.007\sqrt{1-0.66^2}\) y deja intacta la de mercado. Invertir el orden cambia ambos experimentos. El método `fevd()` del modelo usa el mismo orden para descomponer la varianza. La función independiente `compute_fevd` requiere choques ortogonales.

En los órdenes dos y tres, `stoch_simul` usa las mismas columnas para las respuestas con poda. Aplica cada vector en conjunto para conservar los términos cruzados no lineales. Las participaciones en la varianza se calculan con la regla de primer orden. Las respuestas de orden superior parten del estado estacionario. El promedio de trayectorias aleatorias en Dynare puede producir respuestas distintas.

En un modelo que contenga `e_m`, use `model.solve(order=1).irf("e_m", size=.007)` para mantener en cero las demás innovaciones. Si proporciona `sigma` en `stoch_simul` de primer orden, las innovaciones se tratan como independientes. PureMacro conserva las series de los choques inactivos. Para un horizonte de 40 en Dynare, compare las primeras 40 entradas desde el impacto. PureMacro incluye una observación adicional en el horizonte 40. Compare los niveles de la regla de decisión con `oo_.dr.ys`, sobre todo cuando el archivo omite `steady;`.

## 5. Conserve la función de producción en un archivo separado

En una réplica, la función de producción puede estar fuera del modelo. Aquí `net_output` se evalúa con el capital heredado y también en el estado estacionario. Una innovación de productividad de una desviación estándar cambia el producto en `.01 * kbar**.33` al impacto, a primer orden. El capital predeterminado aún no puede ajustarse. Este cálculo permite verificar la derivada y la fecha del capital por separado.

```python
from tempfile import TemporaryDirectory

helper = """function y = net_output(k, z, alpha)
    productive = k.^alpha;
    y = exp(z).*productive;
end
"""
growth = """var y k z;
varexo e;
parameters alpha beta rho;
alpha = 0.33;
beta = 0.95;
rho = 0.8;
external_function(name=net_output, nargs=3);
model;
    y = net_output(k(-1),z,alpha);
    k = beta*alpha*y;
    z = rho*z(-1)+e;
end;
steady_state_model;
    z = 0;
    k = (alpha*beta)^(1/(1-alpha));
    y = net_output(k,z,alpha);
end;
shocks; var e; stderr 0.01; end;
steady;
check;
stoch_simul(order=1,irf=8,nograph);
"""
with TemporaryDirectory() as folder:
    project = Path(folder)
    source = project / "port_growth.mod"
    source.write_text(growth, encoding="utf8")
    (project / "net_output.m").write_text(helper, encoding="utf8")
    compiled = pm.load(source)
    solved = compiled.run()
    response = solved.stoch_simul.irfs["y_e"]
    print(response.head(4))
    kbar = (.33 * .95)**(1 / (1 - .33))
    np.testing.assert_allclose(response.iloc[0], .01 * kbar**.33, atol=1e-12, rtol=0)
```

El lector de Python incorpora `external_function(name=..., nargs=...)` al árbol de la ecuación y lo deriva. Lee como texto el archivo vecino `name.m`. Revise las huellas de los archivos y vuelva a cargar el modelo si modifica una función.

### Una regla por tramos y una raíz escalar

La producción vuelve a su nivel de largo plazo, pero la respuesta a una brecha grande está acotada. Entre −0.5 y 0.5, la regla es \(0.55x+0.02x^2\). Por ello la pendiente en cero es 0.55 y la segunda derivada es 0.04. Puede verificar ambas sin generar datos. La segunda función calcula la raíz positiva de \(y^2=4\). Esta elección sencilla permite verificar que el valor inicial conduce a la raíz deseada.

```python
MODEL = """var y;
varexo e;
parameters ybar rho;
ybar=2; rho=.55;
external_function(name=feedback,nargs=2);
model;
    [name='output'] y=ybar+feedback(y(-1)-ybar,rho)+e;
end;
steady_state_model;
    y=positive_root(ybar^2);
end;
shocks; var e; stderr .01; end;
steady;
check;
stoch_simul(order=1,irf=8,nograph);
"""
FEEDBACK = """function response=feedback(gap,b)
    change=b*gap;
    if gap <= -0.5
        change=-0.5*b;
    elseif gap < 0.5
        change=curved(gap,b);
    else
        change=0.5*b;
    end
    response=change;
end
function q=curved(x,b)
    q=b*x+0.02*x.^2;
end
"""
ROOT = """function level=positive_root(a)
options=optimset('Display','Final','TolX',1e-10,'TolFun',1e-10);
level=fsolve(@(level)level^2-a,1,options);
"""
with TemporaryDirectory() as folder:
    project = Path(folder)
    source = project / "response_rule.mod"
    source.write_text(MODEL, encoding="utf8")
    (project / "feedback.m").write_text(FEEDBACK, encoding="utf8")
    (project / "positive_root.m").write_text(ROOT, encoding="utf8")
    report = inspect_mod(source, ordered=True)
    assert report.exit_code == 0 and len(report.source_hashes) == 3
    rule = pm.load(source)
    run = rule.run()
    np.testing.assert_allclose(run.steady.y, 2)
    np.testing.assert_allclose(run.stoch_simul.irfs["y_e"], .01*.55**np.arange(9))
    dr = rule.solve(order=2).decision_rules()
    np.testing.assert_allclose(dr.ghxx, [[.04]], atol=1e-12)
    print(dr.ghxx)
```

`feedback` se usa en el modelo y se declara al principio del archivo. `positive_root` sólo aparece en `steady_state_model`. El lector encuentra el archivo vecino sin exigir la declaración. La inspección examina ambos archivos sin calcular la raíz. Al cargar el modelo se resuelve la ecuación con SciPy. La solución debe converger y el residuo absoluto debe satisfacer la tolerancia. El valor inicial importa si hay varias raíces.

- En cada función use argumentos escalares distintos y asigne una sola salida al final de cada trayectoria. Puede reasignar variables auxiliares y definir funciones locales más abajo en el archivo. Escriba cada expresión en una línea y use paréntesis si encadena potencias.
- Use una comparación escalar por `if` o `elseif`. Se evalúa la rama activa. En un umbral, las derivadas deben ser compatibles hasta el orden solicitado para certificar la perturbación. El desarrollo local describe la vecindad del punto estacionario. Para estudiar cruces de régimen, examine los límites de la [solución por tramos](occbin_mod.md).
- En un archivo auxiliar exclusivo del estado estacionario puede usar una sola ecuación anónima `fsolve` con un valor inicial y, opcionalmente, `optimset` para `TolX`, `TolFun` y `Display`. La ejecución en Python es silenciosa. Quedan fuera de esta gramática las matrices, los ciclos, el acceso a archivos desde la función y las rutinas de derivación externas.

### Verificación de un ejemplo publicado

Dos ejemplos originales de Dynare 7.2 usan el mismo modelo de crecimiento de Collard. `collard_2001_analytical_steady_state.mod` resuelve una ecuación no lineal de trabajo en un archivo vecino `.m`. En cambio, `collard_2001_theoretical_moments.mod` proporciona valores iniciales. Ambos archivos originales dan una oferta de trabajo estacionaria de 0.29175631. Con una correlación de 0.1 entre los choques, sus participaciones en la varianza del capital son 55% y 45%. Omitir la covarianza daría 50% y 50%.

Frente a Dynare 7.2 en Octave 11.3, las diferencias absolutas máximas de ambos archivos fueron inferiores a `1.5e-14` en niveles estacionarios y medias teóricas, `5.1e-14` en covarianzas, `3.6e-14` en cinco matrices de correlación rezagada y `7.2e-13` puntos porcentuales en participaciones en la varianza. Cada archivo aportó 240 comparaciones de segundo orden. Estas pruebas excluyen las respuestas al impulso. El programa opcional `tools/reference_validation/compare_dynare_collard.py` registra las huellas y los valores de ambos programas. Revise las precauciones siguientes antes de ejecutarlo.

### Un estado estacionario provisto por el autor

Si `nk_baseline.mod` y `nk_baseline_steadystate.m` comparten carpeta, `pm.dynare("nk_baseline")` lee ambos. Revise `report.source_hashes` antes de comparar calibraciones. En este ejemplo de Dynare 7.2 la máxima diferencia absoluta fue inferior a `5e-13` en los 28 niveles de equilibrio e inferior a `1.1e-13` en 400 respuestas al impulso de primer orden.

El lector acepta un archivo regular UTF-8 de hasta 64 KiB. Reconoce los ciclos de transferencia de parámetros y variables del ejemplo o asignaciones explícitas por índice que coincidan con los nombres y posiciones declarados. Las asignaciones escalares siguen el orden del archivo. Se admiten operaciones aritméticas, `exp`, `log`, `sqrt`, condiciones de rechazo y un `fzero` escalar con verificación del residuo. Si hay varias raíces, compare los equilibrios para cada calibración. El método de acotación de Python puede seleccionar otra raíz. Los ciclos generales y la ejecución de código arbitrario quedan fuera del lenguaje.

### ¿Filtrar una gráfica cambia el resultado económico?

Una innovación de uno por ciento eleva el empleo en el primer trimestre. Cada trimestre persiste el 80 por ciento de la brecha. La contratación neta mide el cambio en el empleo. ¿Por qué la contratación se vuelve negativa en el segundo trimestre si el empleo sigue por encima de su nivel estacionario? Compare dos comandos con las mismas ecuaciones.

```python
from tempfile import TemporaryDirectory

with TemporaryDirectory() as tmp:
    file = Path(tmp) / "hiring.mod"
    file.write_text("""
var employment (long_name='Employment gap') hiring;
varexo innovation;
parameters retention;
retention=.8;
model(linear);
  employment=retention*employment(-1)+innovation;
  hiring=employment-employment(-1);
end;
shocks; var innovation; stderr .01; end;
write_latex_parameter_table;
write_latex_dynamic_model;
write_latex_definitions;
collect_latex_files;
stoch_simul(order=1,irf=8,irf_plot_threshold=.011) employment hiring;
stoch_simul(order=1,irf=8,irf_plot_threshold=0) employment hiring;
""", encoding="utf-8")
    study = pm.dynare(file)

document, first, second = study.invocations[-3:]
assert "Employment gap" in document.result
a, b = first.selected_result, second.selected_result
np.testing.assert_allclose(a.to_frame(), b.to_frame())
np.testing.assert_allclose(b.irfs["employment_innovation"], .01*.8**np.arange(8))
assert a.plot() is None
fig = b.plot()
print(b.to_frame("innovation").head(3))
```

En el segundo trimestre la brecha de empleo es 0.008 y la contratación neta es −0.002. Ambas series alcanzan un máximo absoluto de 0.01. La primera gráfica queda vacía y la segunda muestra dos paneles. `irf_plot_threshold` conserva el panel si el máximo absoluto en las fechas solicitadas alcanza o supera el umbral. El valor predeterminado es `1e-10`. Con cero se incluyen las respuestas nulas a choques activos. La figura se dibuja al llamar a `plot()`. Los datos y el CSV conservan todas las series elegidas. La primera fecha de la gráfica es 1 y el primer índice del arreglo es 0.

Los tres comandos de LaTeX devuelven texto. `collect_latex_files` reúne en `document.result` la última versión de cada tipo de esta ejecución. Guárdela con `Path("hiring.tex").write_text(document.result, encoding="utf-8")`. El programa no recorre carpetas. Revise las etiquetas matemáticas antes de compilar un documento de otro proyecto.

### Reproduzca una calibración publicada

Descargue la [revisión de DSGE_mod utilizada en las pruebas](https://github.com/JohannesPfeifer/DSGE_mod/tree/26c21f79e4c6a6b19b18e6330edc5b23489907a4) en `DSGE_mod`. Conserve juntos `Gali_2010_calib_target.mod`, su archivo `_steadystate.m` y `solve_calibration.m`. Ejecute el ejercicio opcional desde la carpeta que contiene `DSGE_mod`.

```text
from puremacro.dsge import read_mod
p = Path("DSGE_mod/Gali_2010/Gali_2010_calib_target.mod")
base = read_mod(p)
for case in (base, base.recalibrate({"hiring_cost_share": .02})):
    assert len(case.source_hashes) == 3
    assert max(abs(case.static_residuals(case.steady_state))) < 1e-10
    result = case.execute_mod_commands().invocations[-1].selected_result
    print(case.parameter_values["psi"], result.irfs["urhat_eps_nu"].iloc[0])
```

La meta es el costo de contratación como proporción del salario. La rutina resuelve cuatro incógnitas y devuelve desviaciones nulas para las ecuaciones lineales. En un modelo en desviaciones, un residuo nulo por sí solo no valida la calibración. Compruebe también las identidades en niveles. Con `q = 1 − β(1 − δ)`, producto marginal en valor `m` y meta `s`, el salario satisface `w = m − qG`. Por lo tanto, el costo de contratación es `G = sm/(1 + sq)`. Las pruebas recuperan las demás cantidades de forma independiente y verifican el efecto de cambiar la meta.

PureMacro reconoce llamadas específicas a solucionadores escalares con verificaciones, sistemas cuadrados de dos a cuatro ecuaciones con una función vecina validada y sistemas `(I−P)x=b` de hasta ocho incógnitas. Verifica la conversión final a logaritmos y las transferencias de desviaciones nulas. Usa las tolerancias de la rama portátil de la prueba de versión reconocida. Evalúa los diagnósticos sin imprimirlos. Los condicionales generales y los programas matriciales de MATLAB todavía requieren una adaptación.

Los programas de `tools/reference_validation` verifican los archivos originales antes de compararlos. `compare_dynare_direct.py` documenta por separado los cambios en la referencia de Octave. Octave no pudo ejecutar la prueba de versión de MATLAB para la calibración por metas y su solucionador también necesitó otro punto inicial. Python usó los tres archivos originales. `check_chari_steady.py` comprueba sólo el estado estacionario de Chari con un intercepto calculado en Python.

## 6. Ejecute un proyecto revisado en Dynare

**Ejecución externa opcional.** Los dos ejemplos siguientes son alternativas manuales. Revise todo el proyecto primero. Al indicar `trusted=True` o `--trusted`, el código se ejecuta con los permisos de su cuenta. La copia de trabajo evita escrituras accidentales con rutas relativas en los originales, pero el código puede acceder a otros archivos y a la red. Las llamadas habituales a `pm.load` y `run` nunca invocan el programa externo.

Guarde las cadenas `growth` y `helper` del primer ejercicio del apartado 5 en `external/port_growth.mod` y `external/net_output.m`. Instale Dynare y Octave e indique en `DYNARE_MATLAB` o en `dynare_path` la carpeta que contiene `dynare.m`. Escoja una carpeta de salida nueva. Por defecto sólo se copia el modelo. Para incluir funciones, datos y otros archivos, indique en `project_root` una carpeta dedicada al proyecto y sin enlaces simbólicos.

```text
from puremacro.dsge import run_dynare

path = Path("external/port_growth.mod")
native = run_dynare(path, trusted=True, project_root=path.parent, outdir="review")
print(native.compare(pm.load(path)))
```

```bash
puremacro-dynare external external/port_growth.mod --trusted --project-root external --outdir review_cli --compare --tol 1e-10
```

El ejemplo se verificó con Dynare 7.2 y Octave 11.3. La mayor diferencia entre las 24 respuestas fue inferior a `7e-14`. Falta verificar `engine="matlab"` con una instalación de MATLAB. Omita `--compare` si el programa requiere código externo. Examine la bitácora y los archivos de salida. Los campos `steady` e `irfs` resumen los valores finales de `oo_.dr.ys` y `oo_.irfs` cuando están disponibles. Que termine la ejecución externa no demuestra que Python pueda resolver el modelo.

`compare` requiere las mismas huellas, definiciones y etiquetas, los parámetros originales y un solo `stoch_simul` final de primer orden con cero periodos simulados. Informa la mayor diferencia absoluta de cada grupo en fechas comunes, desde el impacto en cero. Elija la tolerancia según las unidades y el condicionamiento numérico. Investigue las series faltantes y cualquier diferencia de horizontes.

## 7. Elija la verificación siguiente

- En [archivos lineales de OccBin](occbin_mod.md), compare con la solución sin restricciones y revise las fechas en que se activa cada una. Una sorpresa en el periodo 3 debe dejar intactos los pronósticos del periodo 2.
- Para [estimar](dynare_estimation_workflow.md), autorice la carpeta del CSV declarado mediante `run(data=Path("curso"))`. Compruebe las series y la muestra antes de interpretar la [distribución posterior](dynare_posterior.md). Dos generadores aleatorios distintos pueden dar extracciones diferentes con la misma semilla.
- Para otros modelos, examine los resultados de `inspect_mod`. Conserve el original, ejecute los comandos mediante `run` y [compare los resultados](dynare_comparison.md) antes de emplearlos en su investigación.
