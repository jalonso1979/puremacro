> 🇬🇧 [English](../pension_reform.md) · 🇪🇸 Español

# ¿Quién paga por proteger a los jubilados actuales?

En la fecha 0, antes de que los hogares elijan su consumo, el gobierno anuncia
que la pensión bajará de 0.18 a 0.12 a partir de la fecha 1. En **all**, el
recorte se aplica a todos. En **grandfathered**, quienes ya se habían jubilado
al momento del anuncio conservan su pensión original. En el escenario base,
todos siguen recibiendo 0.18. Ejecute el ejemplo desde la raíz del repositorio.

```bash
python -m tools.reference_validation.pension_reform
```

## Edad y fecha de calendario

En cada fecha conviven tres cohortes del mismo tamaño. A la edad 1 se trabaja
y a las edades 2 y 3 se cobra la pensión. Todos sobreviven hasta la edad 3 y
mueren al final de ese periodo. El rendimiento bruto es 1.04 y el salario es
1 hasta la fecha 0 y 1.05 a partir de la fecha 1 en los tres escenarios. El
ejercicio es de equilibrio parcial con precios exógenos.

El trabajador financia ambas pensiones. La tasa del impuesto sobre la nómina
es la suma de las dos pensiones dividida por el salario vigente. En la fecha
1, proteger a quienes ya se habían jubilado implica pagar 0.12 al nuevo
jubilado y 0.18 al mayor. La tasa asciende a 28.57%, frente a 22.86% si se
recortan ambas pensiones. Desde la fecha 2, las tasas coinciden bajo las dos
reformas.

El [modelo de programación dinámica](dp_modfiles.md) en
`tools/reference_validation/pension_reform.py` resuelve la vida restante de
cada cohorte. Los salarios, impuestos y pensiones se asignan por fecha.
Como `age` empieza en cero cada vez que se resuelve el modelo, `start_age`
indica la edad al momento del anuncio o del ingreso.

```text
working = (age + start_age < 2);
income = working*wage*(1-tax) + (1-working)*pension;
c = R*a + income - a(+1);
maximize log(c);
```

Cada cohorte ingresa sin activos. El anuncio inesperado encuentra a los dos
jubilados con ahorros de 0.300086 y 0.152719 acumulados bajo el régimen
anterior. Los hogares no pueden endeudarse ni dejar herencias. El valor de
continuación es cero en el último periodo.

## Consumo y bienestar

La tabla muestra el consumo en la fecha 0 o al ingresar, lo que ocurra más
tarde. El bienestar se expresa como el cambio porcentual en **todo el consumo
restante del escenario base** que iguala la utilidad logarítmica descontada
de la reforma. El factor de descuento es 0.96. Cada fila compara a la misma
cohorte con y sin reforma.

| Nacimiento | Consumo base | Recorte general | Con protección | Bienestar, general | Bienestar, con protección |
|---:|---:|---:|---:|---:|---:|
| −2 | 0.338827 | 0.338827 | 0.338827 | 0.00% | 0.00% |
| −1 | 0.339370 | 0.309936 | 0.339370 | −8.67% | 0.00% |
| 0 | 0.339914 | 0.300642 | 0.300642 | −11.55% | −11.55% |
| 1 | 0.357266 | 0.359637 | 0.338816 | +0.66% | −5.16% |
| 2 | 0.357266 | 0.359637 | 0.359637 | +0.66% | +0.66% |

El jubilado nacido en −1 reduce su consumo de inmediato si su próxima pensión
va a bajar. Protegerlo traslada el costo al trabajador nacido en la fecha 1.
El trabajador nacido en la fecha 0 paga la tasa antigua y cobra la pensión
reducida bajo ambas reformas.

El programa verifica los presupuestos del hogar y del sistema de pensiones e
imprime la trayectoria completa del consumo. Con una solución interior antes
del último periodo, el consumo crece a un factor `beta*R` y el consumo inicial
es la riqueza restante dividida por `sum(beta**j)` sobre los periodos que
quedan. Con 17 y 65 nodos de activos en [0, 1], el error del método de malla
endógena frente a la solución analítica fue inferior a 1e−12 unidades de
consumo. La diferencia máxima de bienestar entre mallas fue inferior a 1e−11
puntos porcentuales en esta calibración.
