> 🇬🇧 [English](../stacked_adjoint.md) · 🇪🇸 Español

# ¿Cómo afecta al bienestar el calendario del gasto?

Supongamos que el hogar comienza con 70% del capital de estado estacionario.
¿Cuánto varía la utilidad descontada ante un aumento marginal del gasto
público en una fecha determinada? Resolver el sistema adjunto permite
calcular el efecto para **todas las fechas** a partir de un objetivo escalar
y de la trayectoria de transición no lineal.

## Una transición de Ramsey

El gasto absorbe recursos sin entrar directamente en la utilidad. El hogar
tiene utilidad logarítmica y previsión perfecta. Evaluamos la suma finita
$U=\sum_{t=1}^T \beta^{t-1}\log c_t$ sin valor de continuación.
Fijamos el consumo terminal $c_{T+1}$ en su estado estacionario.
Las ecuaciones usan $k_0$ y prescinden de $c_0$ y $k_{T+1}$.

En cada fecha, las variables son consumo y capital. Las ecuaciones son la
de Euler y la restricción de recursos. El gasto de cada fecha entra solo
en su propia restricción de recursos con coeficiente +1. Si numeramos
desde cero, estas son las filas impares de la matriz dispersa `f_g`.
El objetivo depende de las entradas pares del vector de variables apiladas.

```python
import numpy as np
from scipy import sparse
from puremacro.dsge import StackedProblem, solve_stacked_newton_krylov, linearize_stacked

alpha, beta, delta = .33, .96, .10
k_ss = (alpha / (1 / beta - 1 + delta)) ** (1 / (1 - alpha))
c_ss = k_ss ** alpha - delta * k_ss

def ramsey(lead, current, lag, g):
    c, k = current
    return [
        1 / c - beta / lead[0] * (alpha * k ** (alpha - 1) + 1 - delta),
        k + c + g - lag[1] ** alpha - (1 - delta) * lag[1],
    ]

def transition(g):
    problem = StackedProblem(ramsey, [c_ss, .7 * k_ss], [c_ss, k_ss], g,
                             variable_names=["c", "k"], jvp_method="complex")
    result = solve_stacked_newton_krylov(problem, tol=1e-13, jacobian_scale=1.)
    return problem, result

T = 60
weights = beta ** np.arange(T)
spending = .02 * c_ss * .96 ** np.arange(T)
lin = linearize_stacked(*transition(spending))
u_y = np.zeros(lin.n)
u_y[::2] = weights / lin.path[:, 0]
f_g = sparse.csc_matrix(
    (np.ones(T), (np.arange(1, 2*T, 2), np.arange(T))), shape=(lin.n, T)
)
du = lin.gradient(u_y, f_g)
print(lin.residual_norm, lin.nnz, lin.factor_nnz)
print(du[0], du[-1])
```

Las derivadas son aproximadamente −1.063923 en la fecha 1 y −0.013626 en la
fecha 60, en unidades de utilidad descontada por unidad de gasto. Cada
derivada varía el gasto de una fecha y mantiene fijo el de las demás.
El efecto de cambiar toda la trayectoria en la dirección $v$ es `du @ v`.

## Dos verificaciones

Resolvemos de nuevo el problema no lineal tras perturbar el gasto inicial
en ambos sentidos. Después usamos la misma factorización para un segundo
objetivo, el capital terminal $k_T$. Al diferenciar la restricción de
recursos y aplicar las ecuaciones de Euler se cancelan los movimientos
intermedios del capital. El término terminal permanece porque dejamos
de contabilizar la utilidad en $T$.

```python
h = 1e-4
bump = np.zeros(T)
bump[0] = h
up = transition(spending + bump)[1].to_numpy()[:, 0]
down = transition(spending - bump)[1].to_numpy()[:, 0]
fd = weights @ (np.log(up) - np.log(down)) / (2 * h)
assert abs(fd - du[0]) < 2e-8

k_y = np.zeros(lin.n)
k_y[-1] = 1
dk = lin.gradient(k_y, f_g)
np.testing.assert_allclose(du, -u_y[::2] - u_y[-2] * dk, atol=2e-13, rtol=0)
```

Incluso un gradiente preciso puede ser sensible al horizonte. Si extendemos
la misma regla de gasto decreciente hasta 120 periodos, la derivada de la
fecha 1 pasa a −1.063941. La de la fecha 60 pasa a −0.077478 aproximadamente.
Conviene verificar el horizonte y la condición terminal para las fechas
relevantes en cada aplicación.

## Operador y alcance

Sea $F(Y,p)=0$ el sistema apilado con los gradientes escritos en columnas.

$$
J = F_Y,\qquad J^\top\lambda=U_Y,\qquad
\frac{dU}{dp}=U_p-F_p^\top\lambda .
$$

- `linearize_stacked(problem, result)` toma una [solución de Newton apilado](dsge_stacked_newton.md),
  ensambla el jacobiano disperso a partir de los bloques de cada fecha y lo
  factoriza una sola vez con SuperLU. El operador conserva la trayectoria y
  la factorización. Constrúyalo de nuevo para cada solución. La memoria
  depende del relleno de los factores. `nnz` cuenta las entradas de $J$ y
  `factor_nnz` las de ambos factores triangulares.
- `lin.jvp(v)` y `lin.vjp(w)` aplican $J$ y $J^\top$.
  `lin.solve(b)` y `lin.solve(b, transpose=True)` resuelven los sistemas
  correspondientes. Use vectores densos de longitud $N$ o matrices de $N$
  filas con una dirección por columna. $N$ es el número de periodos
  multiplicado por el de variables.
- `lin.gradient(u_y, f_p, direct=u_p)` recibe un gradiente parcial de longitud
  $N$, una matriz de derivadas de los residuos de $N\times P$ densa o dispersa
  de SciPy y un efecto directo opcional de longitud $P$ (cero por defecto).
  Evalúe las derivadas en la misma trayectoria, con $Y$ fijo para las parciales
  respecto de los parámetros. Respete el orden, signo y escala de las ecuaciones.
  Quien realiza el análisis debe verificar estas derivadas y usar ecuaciones
  deterministas y suaves.
- Solo se admiten condiciones de frontera fijas. Se rechazan las restricciones
  de complementariedad y las políticas terminales dependientes del estado.
  Deben coincidir los metadatos, el orden de variables, las fronteras y la
  trayectoria exógena. La norma máxima del residuo recalculado debe reproducir
  la registrada y cumplir `residual_tol=1e-8` en las unidades de las ecuaciones.
  Esto no detecta funciones modificadas con la misma raíz. Las pruebas laterales
  con pasos $10^{-6}\max(1,|Y_i|)$ ayudan a detectar derivadas inconsistentes y
  puntos angulosos. Pueden rechazar ecuaciones suaves con mucha curvatura o si
  el paso sale del dominio. No garantizan la diferenciabilidad en general.
- El operador rechaza pivotes menores o iguales a $N$ veces el épsilon de
  máquina multiplicado por la suma de valores absolutos de la fila original
  correspondiente. Cada solución verifica
  $|Ax-b|\leq \mathrm{solve\_tol}\,(|A||x|+|b|)$ por componente
  para $A=J$ o $J^\top$. El valor predeterminado es `1e-10`. Un error hacia atrás
  pequeño puede coexistir con errores grandes del gradiente en sistemas mal
  condicionados. Ajuste las escalas de las variables y las ecuaciones, y verifique
  las derivadas resolviendo de nuevo el sistema no lineal antes de interpretarlas.

## ¿Cuánto influye el final del horizonte?

Con la trayectoria de gasto anterior, la derivada del bienestar respecto
al gasto del período 60 es −0.01363 si el cálculo termina en 60 y −0.07748
si termina en 120. Al extender el horizonte a 240, la segunda cifra cambia
en menos de 0.000001. Esta comprobación se refiere al ejemplo con utilidad
finita sin valor de continuación. Reproduce los cálculos para 60, 120, 240 y
480 períodos desde el repositorio.

```sh
python -m tools.reference_validation.validate_stacked_adjoint
```
