> 🇬🇧 [English](../investment_research.md) · 🇪🇸 Español

# Investigación de carteras y análisis técnico y fundamental

Estas funciones experimentales amplían
`puremacro.asset_pricing`. Funcionan sin conexión con datos proporcionados por el
usuario y NumPy/SciPy/pandas. Siguen disponibles las [pruebas de riesgo y valoración
de activos](asset_pricing.md). No requieren intermediario, suscripción de datos ni
nuevas dependencias de ejecución. Los ejemplos combinan datos sintéticos con cierres
de fondos y una publicación de inflación. Las comparaciones de carteras
usan rendimientos observados.

El [plan de hitos](../investment_research_milestones.md) registra alcance y evidencia.
Los cuadernos ejecutables son `notebooks/investment_research.py` y
`notebooks/investment_research_es.py`, con sus archivos `.ipynb` ejecutados.

## Evaluación histórica y momento de ejecución

Un rendimiento fechado **t** corresponde al intervalo que termina en el cierre
**t**. La política observa hasta ese cierre y decide. `execution_lag=2`, el valor
predeterminado, ejecuta al cierre siguiente: las nuevas posiciones reciben por
primera vez el rendimiento fechado **t+2**. `execution_lag=1` supone explícitamente
que la decisión podía ejecutarse en su propio cierre. Los rezagos cuentan filas;
el índice proporcionado define el calendario de negociación.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from puremacro import asset_pricing as ap

rng = np.random.default_rng(20261101)
dates = pd.date_range("2020-01-01", periods=300, freq="B")
returns = pd.DataFrame(
    rng.normal([.0002, .0003, .0001], [.008, .014, .006], (300, 3)),
    index=dates, columns=["equity_a", "equity_b", "bond"])
prices = 100 * (1 + returns).cumprod()

def minimum_variance(history):
    covariance = ap.estimate_covariance(history, method="ledoit_wolf")
    return ap.optimize_portfolio(covariance, max_weight=.7).as_series()

policies = {
    "equal_weight": lambda history: ap.equal_weight(history.columns),
    "minimum_variance": minimum_variance,
}
targets = {name: ap.walk_forward_weights(
    returns, policy, min_history=60, window=120, rebalance_every=20)
    for name, policy in policies.items()}
targets["momentum"] = ap.walk_forward_weights(
    prices, lambda history: ap.momentum_weights(history, lookback=40, top_n=2),
    min_history=60, window=120, rebalance_every=20)
runs = {name: ap.backtest_portfolio(returns, weights, cost_bps=15)
        for name, weights in targets.items()}
wealth = pd.DataFrame({name: run.ledger.wealth for name, run in runs.items()})
ax = wealth.plot(title="Trayectorias sintéticas después de costes", ylabel="riqueza")
plt.show()
print(runs["minimum_variance"].ledger.tail(2))
```

Por omisión la cartera comienza en efectivo. Cada fila de objetivos indica todos los pesos
o solo NaN (sin rebalanceo); los pesos son no negativos y suman como máximo uno.
El resto es efectivo. Las posiciones cambian de peso entre rebalanceos. Compras
y ventas pagan `cost_bps` sobre el importe del activo; la contrapartida de efectivo
no paga comisión. Con pesos actuales **v**, objetivos después de costes **w** y
tasa de coste **c**, se resuelve `q + c * sum(abs(q*w - v)) = 1`. La riqueza
después de negociar es **q** veces la anterior, sin financiar simultáneamente
posiciones y comisiones con el mismo efectivo.

`ledger` informa rendimientos netos, riqueza, rotación, coste, peso del efectivo y
residuo contable. Rotación y coste son fracciones de la riqueza previa a negociar.
`weights` contiene pesos después de costes y antes del rendimiento; `trades`,
importes con signo divididos por la riqueza previa. `gross_return` describe esas
mismas posiciones después de costes, no otra estrategia simulada sin comisiones.

Se admiten rendimientos ausentes únicamente sin exposición al activo. La ausencia
de un rendimiento de una posición, exposición no elegible o agotamiento de riqueza
produce un error. El marco booleano `eligibility` debe conocerse al inicio de cada
intervalo. Proporcione el rendimiento final y señale las liquidaciones
en efectivo como se explica a continuación.
Los rendimientos de activos y efectivo deben usar una moneda común de cartera;
no se convierten divisas. Incluya dividendos y otras distribuciones en los
rendimientos totales proporcionados cuando formen parte de la evaluación.
Tanto `walk_forward_weights` como `backtest_policy` limitan el historial que
recibe la regla. Los datos externos que consulte la regla y los objetivos
proporcionados por el usuario quedan bajo la responsabilidad de este.

```python
record = runs["minimum_variance"].to_json()
replayed = ap.replay_backtest(record)
pd.testing.assert_frame_equal(replayed.ledger, runs["minimum_variance"].ledger)
print("Huella de las entradas:", replayed.input_sha256)
```

La repetición conserva entradas fechadas, calendario/zona horaria, objetivos,
elegibilidad y costes. Los calendarios festivos personalizados conservan sus
fechas observadas exactas, no una regla de frecuencia pandas reutilizable.
No guarda funciones ejecutables. La huella detecta cambios
accidentales, sin autenticar datos ni fijar la versión del código. Registre también
la versión de PureMacro y el entorno. Los atributos del resultado son inmutables,
pero sus tablas pandas pueden modificarse; eso no cambia las entradas guardadas.

## ¿Qué pasa cuando cierra un fondo?

Suponga que tiene una participación de cada fondo al último cierre.
[iShares](https://www.ishares.com/us/products/closed-funds/updates) publica
el precio de cierre y el pago final. El intervalo termina en la fecha
indicada para la distribución. BELT paga menos que el último precio y EAOK
paga un poco más.

```python
event_dates = pd.to_datetime(["2026-08-12", "2026-08-17"])
closes = pd.DataFrame({"BELT": [40.04, np.nan], "EAOK": [28.16, np.nan]}, index=event_dates)
redemption = pd.DataFrame({"BELT": [np.nan, 39.926954], "EAOK": [np.nan, 28.166447]},
                          index=event_dates)
panel = ap.total_return_panel(closes, settlement_cash=redemption)
starting = closes.iloc[0]
closed = ap.backtest_portfolio(
    panel.returns, targets=panel.returns * np.nan,
    initial_wealth=starting.sum(), initial_weights=starting / starting.sum(),
    eligibility=panel.eligibility, settlements=panel.settlements,
)
np.testing.assert_allclose(closed.ledger.settlement_cash, [39.926954 + 28.166447])
pd.testing.assert_frame_equal(ap.replay_backtest(closed.to_json()).ledger, closed.ledger)
print(closed.ledger[["net_return", "wealth", "settlement_cash"]])
```

`total_return_panel` usa precios de cierre sin ajustar en una moneda común.
Las tablas deben tener las mismas fechas y los mismos identificadores.
Deje vacías las celdas sin evento. En un desdoblamiento de dos por una,
`splits=2`. Exprese `distributions` por participación **al inicio** del
intervalo. El importe se reinvierte al cierre. El pago `settlement_cash`
sustituye al precio final. Un cero explícito registra una pérdida total.
Un precio o pago ausente nunca implica una pérdida total.

La primera cotización permite invertir a partir del intervalo siguiente.
Al liquidarse un fondo, los recursos pasan a efectivo antes de los retiros
y las decisiones. `state.settled` muestra los fondos liquidados hasta ese
momento. Una orden que reabra la posición produce un error. Registre el
pago neto de cargos de liquidación. El motor no añade una comisión.
Se excluyen los canjes de títulos, las operaciones durante una suspensión
y los retrasos de pago del intermediario. Si ya cuenta con rendimientos
totales ajustados, úselos directamente sin volver a acreditar los pagos.

## Asignación y comparación de estrategias

`estimate_covariance` ofrece covarianza muestral (divisor T−1) y contracción de
Ledoit–Wolf hacia `trace(S)/N * I` (divisor T). No elimina observaciones. Las medias
son descriptivas: el optimizador solo las usa cuando se pasan expresamente como
`expected_returns`.

`optimize_portfolio` minimiza
`risk_aversion/2 * w' Sigma w - return_reward * mu'w + turnover_penalty * ||w-w_prev||1`
con inversión completa, pesos no negativos, límites por activo y un rendimiento
mínimo opcional. La penalización L1 usa restricciones lineales auxiliares. Un
programa lineal independiente sobre el gradiente acota la diferencia respecto al
óptimo convexo. Problemas inviables o soluciones sin certificar generan errores.
`optimality_gap` está en unidades del objetivo; la aceptación compara la brecha
normalizada y la violación de restricciones con `tolerance`. No hay sustitución
silenciosa por pesos iguales ni regularización oculta de la covarianza.
Una varianza final negativa genera un error, incluso si un autovalor negativo
pequeño queda dentro de la tolerancia de redondeo de la descomposición.

Use pesos reales previos a negociar en `previous_weights` para penalizar cambios
desde las posiciones actuales. Esa preferencia no sustituye las comisiones del
registro histórico. Momentos, objetivos y penalizaciones deben compartir unidades
temporales. `efficient_frontier` recibe rendimientos mínimos explícitos; los
inferiores al rendimiento de mínima varianza repiten esa cartera.

```python
covariance = ap.estimate_covariance(returns.iloc[:150])
frontier = ap.efficient_frontier(
    covariance, expected_returns=np.array([.0002, .0003, .0001]),
    targets=[.00012, .00018, .00024], max_weight=.7)
print(frontier.round(6))

# La familia candidata y sus parámetros se fijaron antes de esta muestra.
net = pd.DataFrame({name: run.ledger.net_return for name, run in runs.items()})
evaluation = net.iloc[150:]
comparison = ap.compare_strategies(
    evaluation[["minimum_variance", "momentum"]], evaluation.equal_weight,
    block_length=10, n_boot=499, seed=7)
print(comparison.to_dataframe())
print("Valor p global de la prueba del máximo:", comparison.global_pvalue)
print(ap.risk_summary(evaluation, periods_per_year=252).summary())
```

Se usan bloques circulares conjuntos que preservan dependencia entre estrategias.
El máximo centrado, unilateral y sin studentizar contrasta si algún candidato
mejora la media aritmética del rendimiento neto del referente. La corrección de
Monte Carlo es `(exceedances+1)/(B+1)`. Los valores p cubren la familia incluida;
los intervalos son **puntuales**, no simultáneos. Estacionariedad y dependencia
débil apropiada son supuestos, no garantías comprobadas. Incluya todas las
configuraciones exploradas en la muestra de evaluación. No se corrigen búsquedas
omitidas, cambios de régimen ni costes ausentes. La división ilustrativa es
sintética, no una confirmación empírica independiente.

## ¿Qué posiciones explican las mayores pérdidas?

Las ponderaciones de una cartera de ahorro cambian con los rendimientos.
Dadas las posiciones de hoy, ¿qué operaciones reducirían la pérdida media
en el peor décimo de los escenarios? ¿Cuánto aporta cada activo a esa pérdida?

El primer cálculo parte de ponderaciones iguales. Sustitúyalas por las que
tiene hoy. Si toda la riqueza está invertida, un límite de rotación de 0.30
permite vender 15% y comprar 15%. El segundo cálculo evalúa otra regla con
el calendario y los costos de las estrategias anteriores. Omite el límite de
rotación porque `walk_forward_weights` solo entrega el historial de rendimientos.
La siguiente sección usa `backtest_policy` para incorporar la cartera que se
posee al decidir.

```python
prior = ap.equal_weight(returns.columns)
choice = ap.optimize_expected_shortfall(
    returns.iloc[:120], alpha=.10, max_weight=.60,
    previous_weights=prior, max_turnover=.30, wasserstein_radius=.0005)
print(choice.to_dataframe())
print(choice.expected_shortfall, choice.robust_expected_shortfall)
np.testing.assert_allclose(choice.risk_contributions.sum(), choice.expected_shortfall)
assert choice.turnover <= .30 + 1e-9

def select(history):
    return ap.optimize_expected_shortfall(
        history, alpha=.10, max_weight=.70, wasserstein_radius=.0005).as_series()

orders = ap.walk_forward_weights(
    returns, select, min_history=60, window=120, rebalance_every=20)
trial = ap.backtest_portfolio(returns, orders, execution_lag=2, cost_bps=15)
scored = net.assign(robust=trial.ledger.net_return).iloc[150:]
print(ap.compare_expected_shortfall(
    scored[["robust", "minimum_variance"]], scored.equal_weight,
    alpha=.10, block_length=10, n_boot=499, seed=7))
```

- Use una tabla fechada de **rendimientos totales simples en decimales** por
  periodo. Los límites por activo pueden darse en una Serie con sus nombres.
  `probabilities` acepta una Serie por fecha con masas no negativas que sumen
  uno. Por omisión cada fila recibe el mismo peso.
- La pérdida esperada en la cola (ES o CVaR) promedia exactamente la masa
  `alpha` de las mayores pérdidas y reparte proporcionalmente los empates en
  el corte. Una contribución negativa compensa pérdidas en esos escenarios.
  Para una cartera fija use `ap.expected_shortfall(r, alpha=.10, method="fractional")`.
  El método histórico predeterminado incluye todas las filas en su cuantil
  interpolado. Véase [Rockafellar y Uryasev](https://sites.math.washington.edu/~rtr/papers/rtr187-CVaR2.pdf).
- Con `wasserstein_radius=0` se acepta la distribución observada. Un radio
  positivo permite cambiarla. Con distancia de Wasserstein de orden uno y
  costo de transporte L1, la ES del peor caso añade
  `radius * max(weight) / alpha`. Reducir en 0.005 el rendimiento del activo
  de mayor peso en el peor 10% de la masa cuesta 0.0005 en esta métrica.
  La fórmula supone soporte irrestricto y permite pérdidas superiores al 100%
  bajo estrés. Fije el radio antes de la evaluación para estudiar sensibilidad.
  El radio carece de garantía estadística. Véase
  [Kuhn, Shafiee y Wiesemann, §8](https://optimization-online.org/wp-content/uploads/2024/11/DRO-1.pdf#page=168).
- `target_return` restringe la media de los escenarios originales. La función
  objetivo suma `turnover_penalty * turnover` a la ES del peor caso. El registro
  cobra por separado las operaciones realizadas. El algoritmo verifica la
  factibilidad y calcula una cota inferior con los multiplicadores del programa
  lineal. Una solución inviable o sin verificar genera un error.
- Un valor negativo de `difference` indica una ES realizada menor que la de
  referencia. Se remuestrean los mismos bloques de fechas para todas las
  estrategias y se calcula la cola de cada una. Los percentiles puntuales
  describen la variación de las series netas observadas bajo estacionariedad
  y dependencia débil. Pocos datos en la cola, cambios estructurales y el
  ajuste sobre la muestra de evaluación limitan su interpretación.

### Una comparación con rendimientos mensuales observados

Con las [25 carteras estadounidenses por tamaño y valor en libros sobre valor de mercado](https://mba.tuck.dartmouth.edu/pages/faculty/Ken.French/Data_Library/tw_5_ports.html),
la pérdida mensual media en el peor 10% fue **8.83%** con pesos iguales,
**7.70%** con mínima varianza de Ledoit y Wolf, **7.70%** con ES por escenarios
y **7.72%** con ES robusta. La rotación anual fue 53.35% para la ES robusta
y 46.62% para la mínima varianza. La diferencia de pérdidas fue de 0.017 puntos
porcentuales, con un intervalo de remuestreo pareado de 95% entre −0.156 y
0.156 puntos. Hay poca evidencia para preferir la regla más compleja.

Ejecute `python -m tools.reference_validation.portfolio_selection` desde la
raíz del repositorio. El programa lee dos archivos de French en la caché
local o recibe las rutas de ambos ZIP. Evalúa enero de 1990 a diciembre de
2025 con ventanas móviles de 120 meses, decisiones trimestrales, rezago de
dos filas, tope de 20%, 10 puntos base por compra o venta, radio fijo de 0.001
y 4,999 remuestras pareadas por bloques de 12 meses. Los rendimientos de las
carteras académicas están revisados. Se cobran operaciones entre carteras y
se omiten las internas. Estos datos no permiten determinar qué operaciones
podía realizar un inversionista en tiempo real.

## ¿Cuándo conviene pagar por ajustar la cartera?

Vender un activo para comprar otro genera dos comisiones. Si el riesgo de
cola baja poco, puede convenir conservar la cartera. Siguiendo el enfoque de
un periodo de [Boyd y coautores](https://web.stanford.edu/~boyd/papers/cvx_portfolio.html),
`rebalance_expected_shortfall` incorpora estos costos al elegir las operaciones.
El programa lineal utiliza matrices dispersas y optimiza el periodo siguiente.
Si usa rendimientos diarios, el objetivo sigue siendo de un día aunque
la decisión se tome cada 20 días.

Por cada peso de riqueza inicial, `v` representa las posiciones en activos
riesgosos antes de operar, `x` las nuevas posiciones y `b` el efectivo restante.
Con una comisión proporcional `c = cost_bps / 10000`, la cartera se financia
con sus propios recursos si cumple

```text
turnover = sum(abs(x - v))
fee = c * turnover
sum(x) + b = 1 - fee
loss = fee - returns @ x - cash_return * b
```

Se minimiza la ES de estas pérdidas más `wasserstein_radius * max(x) / alpha`
si se aplica la prueba de estrés anterior. Use una tasa de efectivo conocida
al decidir. Por omisión toda la riqueza puede mantenerse en efectivo. Aquí el
efectivo debe representar entre 5% y 20% de la riqueza **después de comisiones**
y cada activo riesgoso puede alcanzar 60%. La suma de compras y ventas puede
llegar a 50% de la riqueza **antes de operar**. La opción `target_return`
fija un piso al rendimiento neto medio con las probabilidades proporcionadas.

```python
def decide(history, holdings, cost_bps):
    return ap.rebalance_expected_shortfall(
        history, previous_weights=holdings, cost_bps=cost_bps,
        alpha=.10, min_cash=.05, max_cash=.20, max_weight=.60,
        max_turnover=.50, cash_return=.0001)

quote = decide(returns.iloc[:120], prior, 15)
print(quote.to_dataframe())
print(quote.cash_weight, quote.fee, quote.expected_shortfall)
print(quote.max_cash_shadow_price)
np.testing.assert_allclose((1 - quote.fee) * quote.weights - prior.to_numpy(),
                           quote.trades, atol=1e-12)
assert quote.optimality_gap < 1e-7
```

En el ejemplo se conserva 20% en efectivo y se pagan unos 4.79 puntos base.
El precio sombra del límite superior de efectivo es aproximadamente 0.008.
Elevarlo en 0.01 podría reducir la ES en alrededor de 0.00008 localmente.
Cada tope por activo, los límites de efectivo y el límite opcional de rotación
tienen precios sombra. En un punto con cambio de pendiente puede haber varios
valores válidos. Conviene resolver de nuevo para cambios grandes. El algoritmo
reconstruye las comisiones a partir de las operaciones y compara el resultado
con una cota inferior del programa lineal. Un escenario extremo que favorezca
el pago de comisiones ficticias puede impedir la verificación y generar un error.

### Decidir con el saldo de la cuenta al cierre

`backtest_policy` entrega a la regla los rendimientos recientes y un objeto
`PortfolioState`. Este contiene las posiciones tras rendimientos y flujos
externos, la riqueza, el efectivo y las órdenes pendientes. La regla espera a
que se ejecuten las órdenes previas y conserva la cartera si empata con la
mejor alternativa. Devolver `None` mantiene vigentes las órdenes anteriores.
Enviar de nuevo las ponderaciones de hoy puede generar operaciones si los
precios cambian antes de la ejecución.

```python
def policy(history, state):
    if not state.pending.empty:
        return None
    order = decide(history, state.weights, state.cost_bps)
    return order.as_series() if order.trade_required else None

flows = pd.Series([500., -2500.], index=returns.index[[79, 159]])
account = ap.backtest_policy(
    returns, policy, initial_wealth=10_000, initial_weights=.9 * prior,
    cash_flows=flows, cash_returns=.0001, min_history=60, window=120,
    rebalance_every=20, execution_lag=2, cost_bps=15)
ledger = account.ledger
print(ledger.loc[flows.index, ["wealth", "cash_flow", "withdrawal_turnover"]])
opening = ledger.wealth.shift(1, fill_value=10_000.)
np.testing.assert_allclose(ledger.wealth,
                           opening * (1 + ledger.net_return) + ledger.cash_flow)
pd.testing.assert_frame_equal(ap.replay_backtest(account.to_json()).ledger, ledger)
```

- `initial_weights` describe posiciones que ya se poseen y no generan comisión
  de entrada. Depósitos y retiros se expresan en unidades monetarias. Un retiro
  usa primero el efectivo y después vende activos en proporción a sus saldos
  para cubrir el faltante y las comisiones. `withdrawal_turnover` mide esas
  ventas como fracción de la riqueza inicial del periodo. El rendimiento
  neto excluye flujos externos e incluye las comisiones. La rotación suma
  compras y ventas por retiros aunque las operaciones con signo se compensen.
- Con dos filas de rezago pueden cambiar los precios y las posiciones antes
  de operar. El límite de rotación y la comisión estimada corresponden al
  cierre de la decisión. La rotación realizada puede superar ese límite.
  El registro cobra la comisión realizada una sola vez.
- `account.targets` registra las decisiones por fecha. Al reproducir el
  ejercicio se usan esos objetivos sin volver a ejecutar la regla.
  Proporcionar posiciones iniciales o flujos activa `puremacro.backtest.v2`.
  Los registros originales `v1` siguen siendo reproducibles.

### ¿Operar menos redujo las pérdidas de cola?

Ejecute `python -m tools.reference_validation.dynamic_portfolio` con los mismos
archivos de French. Ambas reglas invierten toda la riqueza, usan radio de
ambigüedad cero y pagan 10 puntos base por compra o venta. Solo la segunda
incorpora las comisiones al decidir las ponderaciones.

| Regla trimestral, 1990–2025 | Rotación anual | Comisiones anuales (pb) | ES mensual, peor 10% |
|---|---:|---:|---:|
| Minimizar ES antes de comisiones | 51.63% | 5.16 | 7.705% |
| Minimizar ES después de comisiones | 39.73% | 3.97 | 7.748% |

Ambas reglas generaron 144 órdenes trimestrales. La segunda estimó comisiones
de 3.75 puntos base al año con los precios observados al decidir. La ejecución
en los cierres siguientes costó 3.97. Su ES mensual neta fue **0.044 puntos
porcentuales mayor** que la de la primera regla, con un intervalo pareado
de 95% entre −0.004 y 0.095 puntos. Las 4,999 remuestras de
bloques de 12 meses usan los rendimientos realizados sin volver a estimar las
reglas. La rotación fue menor y el signo de la diferencia en riesgo de cola
sigue abierto. Se mantienen las limitaciones por revisiones de datos y costos
internos de operación omitidos.

## ¿Cuándo conviene acercar la cartera a ponderaciones iguales?

Suponga que una cartera de mínima varianza estimada funciona bien en
mercados tranquilos. Al subir la volatilidad, ¿conviene dar más peso a la
cartera equiponderada? Para averiguarlo, use decisiones cuyo periodo de
inversión ya terminó. Conserve las ponderaciones de la candidata tal como
se conocían en la fecha de cada decisión.

```python
candidates = ap.walk_forward_weights(
    returns, minimum_variance, min_history=40, window=40, rebalance_every=5)

def blend(history, state):
    past_targets = candidates.loc[:state.date]
    fit = ap.conditional_shrinkage(
        history, past_targets, execution_lag=state.execution_lag,
        horizon=5, state_window=20, validation_window=20,
        min_observations=12, bandwidth=1.)
    assert fit.last_outcome <= state.date
    assert (fit.validation.index < state.date).all()
    return fit.as_series()

mixed = ap.backtest_policy(
    returns, blend, min_history=120, rebalance_every=5,
    execution_lag=2, cost_bps=15)
print(mixed.targets.dropna().tail(2))
```

La candidata utiliza los 40 rendimientos diarios hasta la fecha de decisión.
En cada decisión posterior, `conditional_shrinkage` compara la candidata con
1/N en hasta 20 periodos de inversión completos. A la decisión de la fila
`i` le corresponden los rendimientos de `i+2` a `i+6`. Los rendimientos
de cada activo se componen por separado durante cinco días, de modo que
las ponderaciones pueden variar. La última candidata aporta los pesos de
hoy y aún carece de resultado observado. Restringir las fechas no corrige
una cartera construida con datos futuros.

El estado es la desviación estándar muestral de los últimos 20 promedios
diarios de los rendimientos de los activos. Un núcleo gaussiano da más peso
a las decisiones con estados similares. Con `bandwidth=1` se mide la
distancia en desviaciones estándar históricas del estado. Use
`bandwidth=None` para dar el mismo peso a cada decisión completa. También
puede proporcionar una serie `indicator` conocida al cierre de cada decisión.

Sea `C` el rendimiento histórico de la candidata y `D` el de 1/N menos
`C`. La fracción invertida en 1/N minimiza la varianza ponderada de `C + s*D`.
Es igual a `-Cov(C,D)/Var(D)` acotada al intervalo [0, 1]. Si la varianza
de la diferencia es numéricamente cero, todas las combinaciones empatan.
En ese caso se elige 1/N y se indica `degenerate=True`. Consulte las fechas,
rendimientos y ponderaciones del núcleo en `fit.validation`.
`fit.effective_n` mide la concentración de los pesos. Los periodos
traslapados pueden compartir observaciones. La estimación usa rendimientos
antes de comisiones y la evaluación histórica descuenta los costos.

[Lassance y Martin-Utrera](https://doi.org/10.1093/rof/rfag052) usan el
sentimiento de los inversionistas para ajustar la matriz de covarianzas
mediante una correlación objetivo con 1/N. Este ejemplo estima directamente
la combinación de las ponderaciones de cartera. Compare ambas reglas, con y
sin condicionamiento, en las mismas fechas reservadas antes de atribuir
una mejora a la variable de estado.

### ¿Ayudó la volatilidad en las carteras observadas?

Cada trimestre se compararon los últimos 40 trimestres completos usando
la volatilidad de 12 meses y la misma regla de mínima varianza de 120 meses.
En las 144 decisiones, el mínimo de varianza asignó peso cero a la regla
equiponderada. El ajuste incondicional coincidió. En el periodo de evaluación
retrospectiva 2016–2025, ambos reprodujeron la cartera de mínima varianza de
Ledoit–Wolf. La muestra no aporta evidencia de valor adicional para este
indicador de volatilidad. Reproduzca el cálculo con
`python -m tools.reference_validation.conditional_portfolio`.

### ¿Se repite el resultado en fondos por país?

La [lista de países de 1996](https://www.govinfo.gov/content/pkg/FR-1996-05-29/html/96-13388.htm)
fija un segundo universo de 17 fondos. Con las mismas reglas, ambas
combinaciones estimadas eligieron mínima varianza en las 18 decisiones
trimestrales. De julio de 2021 a diciembre de 2025 su volatilidad anualizada
fue 13.59% frente a 16.04% con pesos iguales. Los rendimientos compuestos
anuales netos fueron 6.69% y 8.99%. El intervalo pareado de 95% para la
diferencia va de −6.82 a +2.07 puntos porcentuales.
La [serie del emisor](https://www.ishares.com/us/products/239607/ishares-msci-australia-etf)
usa valores netos de los activos redondeados y distribuciones reinvertidas.
Todos sobrevivieron. El ejemplo de liquidación es una verificación aparte.

## ¿Conviene la misma operación a los precios de compra y venta?

Cada dólar de un activo se valora al precio de referencia. Comprarlo
cuesta `ask/mark` y venderlo rinde `bid/mark`. En el primer activo
simulado, la compra cuesta 20 puntos básicos y la venta 10. A ambas se
suma una comisión de 1 punto básico. El optimizador usa los costos al
decidir y la cuenta aplica los vigentes al ejecutar la orden. Los dos
respetan la misma [restricción presupuestaria](https://docs.mosek.com/portfolio-cookbook/transaction.html).

```python
quotes = ap.ExecutionCosts.from_quotes(
    bid=prices * [.999, .998, .9995],
    ask=prices * [1.002, 1.001, 1.0005],
    mark=prices,
)
def after_cost(history, state):
    order = ap.rebalance_expected_shortfall(
        history, previous_weights=state.weights, cost_bps=state.cost_bps,
        buy_bps=state.buy_bps, sell_bps=state.sell_bps,
        max_cash=.10, max_weight=.60, alpha=.10,
    )
    return order.as_series()

priced = ap.backtest_policy(
    returns, after_cost, min_history=60, window=60, rebalance_every=20,
    cost_bps=1., execution_costs=quotes,
)
ledger = priced.ledger
np.testing.assert_allclose(ledger.cost, ledger.execution_cost + ledger.turnover/10000)
pd.testing.assert_frame_equal(ap.replay_backtest(priced.to_json()).ledger, ledger)
print(ledger.loc[ledger.turnover > 0, ["cost", "execution_cost", "wealth"]].head())
```

Valore las posiciones con los mismos precios usados en los rendimientos.
Por omisión se usa el punto medio. Para proporcionar directamente los
dos paneles de costos adicionales, use `ExecutionCosts(buy_bps, sell_bps)`.
Si un retiro exige vender activos, se aplican los costos de venta del
día. Un reajuste requiere ambas tasas para todos los activos en cartera
y los que se desea comprar. Las fechas y el orden de las columnas deben
coincidir. Una cotización no garantiza la ejecución de una orden grande.

### ¿Qué cambia con precios de cierre observados?

Conserve las 18 decisiones, use los [cierres mensuales](https://www.digrin.com/stocks/detail/EWA/price)
y acumule los dividendos hasta el fin de mes. Con 10 puntos básicos por
compra y venta, el rendimiento compuesto anual fue 8.98% con pesos
iguales y 6.67% con mínima varianza. En el peor décimo de los meses las
pérdidas medias fueron 6.99% y 6.22%. El intervalo pareado de 95% para
la diferencia de pérdidas incluye el cero. Cuatro pagos pasaron al mes
siguiente. Esperar a la fecha de pago cambió los rendimientos anuales
en 0.16 puntos básicos como máximo.

La función `ap.edge_spread(open_prices, high, low, close, window=60,
signed=True)` aplica el estimador de [Ardia, Guidotti y Kroencke](https://doi.org/10.1016/j.jfineco.2024.103916).
Devuelve el **diferencial completo** en decimales. Use precios diarios
en una base común. Rezague una sesión y multiplique el valor absoluto
por 5,000 para obtener el costo simétrico en puntos básicos por lado.
En las tres primeras operaciones faltan datos diarios y se conservan
10 puntos básicos. Con [precios diarios](https://stockanalysis.com/etf/ewa/history/)
para las otras 15 decisiones, los rendimientos anuales son 8.97% y
6.65%. En 111 de las 255 estimaciones el cuadrado estimado es negativo.
Al truncarlo en cero, los rendimientos son 8.98% y 6.66%. Las diferencias
ilustran el ruido de estimación. Faltan las cotizaciones históricas de
compra y venta, los precios efectivos de ejecución y la hora del abono.

## ¿Cuánto costó ejecutar la orden?

Comparemos la compra de toda la orden al precio medio de la decisión con
las operaciones ejecutadas y las acciones pendientes al final del plazo.
Es un ejercicio de [costo de ejecución](https://www.cfainstitute.org/sites/default/files/-/media/documents/book/rf-publication/2015/rf-v2015-n4-1-pdf.pdf#page=43).
En este ejemplo construido, el inversionista pide 100 acciones a un precio
medio de 10 y recibe sólo 60. Use cantidades con signo (positivo para las
compras), una moneda común y el importe de la comisión por operación.
Las fechas y horas deben incluir la zona horaria.

```python
clock = pd.date_range("2025-01-02 15:00", periods=6, freq="s", tz="UTC")
orders = pd.DataFrame([["buy", "X", clock[1], 100]],
                      columns=["order_id", "asset", "decision_at", "quantity"])
fills = pd.DataFrame([["f1", "buy", clock[3], 60, 10.025, .30]],
                     columns=["fill_id", "order_id", "filled_at", "quantity", "price", "commission"])
quotes = pd.DataFrame({"asset": "X", "quoted_at": clock[[0, 2, 4]],
                       "bid": [9.99, 10.01, 10.04], "ask": [10.01, 10.03, 10.06]})
pending = ap.implementation_shortfall(orders, fills, quotes, max_age="2s")
assert pd.isna(pending.totals.shortfall)
execution = ap.implementation_shortfall(orders, fills, quotes, max_age="2s", horizon_at=clock[5])
print(execution.fills[["fill_quote_at", "touch", "price_improvement"]])
costs = ["timing_cost", "spread_cost", "commission", "opportunity_cost", "shortfall", "shortfall_bps"]
print(execution.totals[costs])
np.testing.assert_allclose(execution.totals[costs], [1.20, .30, .30, 2., 3.80, 38.])
```

El precio medio sube dos centavos antes de la operación. En las
60 acciones esto representa 1.20. Pagar 10.025 en vez del precio de
venta anunciado de 10.03 ahorra 0.30 y deja un costo de 0.30 sobre
el precio medio de ejecución. La comisión suma 0.30. Las 40 acciones
pendientes cuestan otros 2.00 a un precio medio final de 10.05. El
total es 3.80, o 38 puntos base sobre los 1,000 solicitados. Sin un
plazo final el costo total de esta orden parcial queda sin determinar.

Cada evento usa la última cotización estrictamente anterior del mismo
activo. Si falta o es demasiado antigua, el programa avisa con un error.
Use `allow_exact_matches=True` sólo si la cotización simultánea ya era
observable. Para la cartera, el denominador es la suma de los valores
absolutos de las órdenes a los precios medios de decisión. Un costo
negativo indica que se obtuvo un precio mejor que la referencia. Este
cálculo por sí solo no aísla el efecto de la orden sobre el precio.

En un minuto de la [muestra de Nasdaq de LOBSTER](https://php.lobsterdata.com/info/DataSamples.php),
507 operaciones de 461 órdenes pasivas completadas de SPY arrojan
−0.594 puntos base antes de comisiones. La hora de envío aproxima la de
decisión y las cotizaciones provienen de una sola bolsa. Excluir órdenes
canceladas o incompletas selecciona operaciones pasivas exitosas. Esta
cifra no permite estimar el costo de negociar los fondos por país.

## ¿Qué efecto tendría un escenario macroeconómico adverso sobre la cartera?

Estime para cada activo una regresión del rendimiento decimal sobre una
constante y las sorpresas observadas. `available_at` indica la última fecha
de publicación de **todos** los datos de cada fila, incluidas las revisiones
utilizadas. Proporcione una sola edición por periodo. `as_of` excluye las
publicaciones posteriores. El ejemplo agrega exposiciones conocidas al
panel sintético para verificar las unidades y el efecto de retrasar un día
la publicación.

```python
units = {"rate": "pp", "inflation": "pp"}
factors = pd.DataFrame(np.random.default_rng(23).normal(0, [.03, .10], (len(returns), 2)),
                       columns=list(units), index=returns.index)
panel = returns + factors.to_numpy() @ np.array([[-.06, -.03, -.08], [-.02, .01, -.05]])
releases = pd.Series(panel.index + pd.Timedelta(days=1), index=panel.index)
exposure = ap.fit_macro_exposures(
    panel, factors, available_at=releases, as_of=panel.index[-1], units=units, hac_lags=3)
assert exposure.available_at.max() <= panel.index[-1]
print(exposure.to_dataframe())
observed = exposure.scenarios()
pd.testing.assert_frame_equal(observed.returns, exposure.returns)
stress = pd.Series({"rate": .05, "inflation": .15})
joint = exposure.scenarios(stress, units=units)
adjustment = exposure.return_changes(stress - exposure.shocks, units=units)
np.testing.assert_allclose(observed.returns + adjustment, joint.returns)
stressed = joint.rebalance(previous_weights=prior, max_cash=0, cost_bps=10,
                           alpha=.10, max_weight=.60)
print(stressed.to_dataframe())
```

Un choque de 0.05 puntos porcentuales equivale a cinco puntos básicos. Las
pendientes miden rendimientos decimales por punto porcentual. Los errores
estándar usan el núcleo de Bartlett con tres rezagos de las filas incluidas.
`return_changes` transforma cambios en los factores en cambios en los
rendimientos ajustados. Para usar la [respuesta de un modelo](dp_economy.md)
deben coincidir la variable económica, la unidad y el intervalo. Por ejemplo,
una tasa real anual y una sorpresa nominal en la ventana de un anuncio son
variables distintas.

`scenarios` conserva juntos los residuos de **todos los activos** en cada
fecha y sustituye los regresores. Supone que la distribución residual sigue
siendo aplicable bajo tensión. Proporcione un vector para un choque común
o una tabla para un choque distinto por fecha de los residuos. Las
probabilidades son iguales por defecto. Puede usar una serie fechada
`probabilities` que sume uno. Cada fila es una alternativa para un mismo
intervalo. Una respuesta al impulso sigue una trayectoria en el tiempo y
no aporta probabilidades.

### Verificación con 370 meses observados

Se suman las [sorpresas monetarias de la Reserva Federal de San Francisco](https://www.frbsf.org/research-and-insights/data-and-indicators/us-monetary-policy-event-study-database/)
de los eventos combinados de cada mes. La medida de inflación es el
crecimiento del mes anterior del [IPC desestacionalizado](https://fred.stlouisfed.org/series/CPIAUCSL)
menos su media de los doce meses precedentes. Es una desviación respecto a
un pronóstico mecánico. Falta el IPC de octubre de 2025 en esta edición.
Se excluyen los rendimientos de noviembre y diciembre y quedan enero de
1995 a octubre de 2025. Todas las filas usan la fecha de corte del estudio.
No disponemos de las ediciones en tiempo real.

Fijar ambos factores en sus percentiles marginales 90 es un supuesto del
ejercicio. La mediana del R² de las 25 regresiones es apenas 0.18%. Con
un límite de 20% por posición, pasar de la cartera óptima histórica a la
del escenario adverso exige compras de 10.75% y ventas de 10.75%. Antes
de comisiones, la pérdida media del peor décimo de meses bajo tensión baja
1.53 puntos básicos, mientras que la pérdida histórica correspondiente
sube 4.57. Se estima y evalúa con la misma muestra. Ejecute
`python -m tools.reference_validation.macro_portfolio` para consultar
las exposiciones, los errores estándar y las dos asignaciones.

## ¿Qué información de inflación se conocía al decidir?

El IPC de Estados Unidos de noviembre de 2014 se publicó en diciembre.
Empareje la primera publicación con el último pronóstico anterior para el
mismo mes de referencia. Ambas cifras provienen de la
[Reserva Federal de Cleveland](https://www.clevelandfed.org/indicators-and-data/inflation-nowcasting).
Use el final del día del pronóstico porque la fuente sólo informa la fecha.

```python
reference = pd.Period("2014-11", freq="M")
zone = "America/New_York"
actual = pd.DataFrame({
    "reference_month": [reference], "actual": [-.256689],
    "released_at": [pd.Timestamp("2014-12-17 08:30", tz=zone)],
})
forecasts = pd.DataFrame({
    "reference_month": [reference], "forecast": [-.143693],
    "forecast_at": [pd.Timestamp("2014-12-16 23:59:59", tz=zone)],
})
matched = ap.match_inflation_releases(
    actual, forecasts, as_of=pd.Timestamp("2014-12-17 09:00", tz=zone),
    release_unit="mom_sa_pct", forecast_unit="mom_sa_pct",
)
np.testing.assert_allclose(matched.surprise, [-.112996])
print(matched)
```

El error se mide en puntos porcentuales de inflación mensual desestacionalizada
sin anualizar. Use una zona horaria común y verifique el índice y la población.
Se incluye una publicación justo a la hora de corte y se excluye un pronóstico
con la misma hora que la publicación. Alinee las sorpresas con el **mes de
publicación**. Para estimar exposiciones, tome la última fecha de disponibilidad
entre el rendimiento y la publicación de cada mes.

Con 131 publicaciones hasta octubre de 2025, usamos 60 meses completos en
cada decisión. El escenario fija la sorpresa en el percentil 90 de esa
ventana. De enero de 2020 a diciembre de 2025 la pérdida media del peor
décimo de los meses fue 8.44% neto al usar el escenario y 8.79% con
escenarios históricos. La rotación anual subió de 106% a 132%. El intervalo
pareado de 95% para la diferencia de pérdidas incluye el cero. Los rendimientos
mensuales incluyen días previos al anuncio. Las carteras de French están
revisadas. El ejercicio mide una asociación retrospectiva.

### ¿Qué rendimiento comienza después del anuncio?

Si el dato se divulga a las 08:30, el rendimiento desde el cierre de ayer
hasta el de hoy incluye horas previas al anuncio. Con estos rendimientos
ilustrativos, el primer intervalo completo va del cierre de hoy al de mañana.

```python
closes = pd.date_range("2014-12-16 16:00", periods=3, tz=zone)
session_returns = pd.DataFrame({"example": [-.03, .004]}, index=closes[1:])
after_news = ap.post_release_returns(
    session_returns, pd.DatetimeIndex(actual.released_at),
    interval_starts=pd.Series(closes[:-1], index=closes[1:]), as_of=closes[-1],
)
np.testing.assert_allclose(after_news.returns.example, [.004])
print(after_news.to_dataframe())
```

Indique los límites de cada sesión con zona horaria, festivos y cierres
anticipados. Se excluye todo intervalo que comience exactamente al
publicarse el dato. `max_delay` limita la espera hasta iniciar la
exposición, por omisión a 24 horas. Para acumular varios intervalos
estos deben ser contiguos. Al estimar un modelo, `after_news.ends`
marca la primera fecha posible de disponibilidad de cada rendimiento.

En las [25 carteras de French](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/tw_5_ports.html),
la correlación entre el error del IPC y el rendimiento con pesos iguales
en 70 anuncios de enero de 2020 a octubre de 2025 fue −0.069 para el mes
de publicación y −0.017 para el primer intervalo completo entre cierres.
El intervalo pareado de 95% para el cambio fue de −0.266 a +0.306. Esta
ventana excluye la reacción inmediata del mercado.

## Indicadores técnicos

```python
indicators = ap.technical_indicators(prices)
print(indicators["equity_a"][["rsi", "macd", "momentum"]].tail(3))
```

Las columnas son `(asset, indicator)` y conservan los NaN iniciales. SMA y EMA
utilizan datos hasta el cierre actual. EMA comienza con una media simple y sigue
con `alpha=2/(span+1)`. MACD resta las EMA rápida y lenta inicializadas por separado;
su señal empieza con la primera media completa de valores MACD válidos. Otros
proveedores pueden inicializar de otra forma. RSI usa `alpha=1/period` de Wilder
y asigna 50 a una serie constante. Las bandas de Bollinger usan desviación
poblacional (`ddof=0`). Los máximos/mínimos de ruptura excluyen el cierre actual.
`momentum_weights` exige precios positivos completos en la ventana final, resuelve
empates por nombre de activo y conserva efectivo sin momentum positivo. Son
observaciones, no pruebas de predictibilidad; el evaluador aplica el rezago.

## Fundamentos disponibles en la fecha de valoración

```python
facts = pd.DataFrame({
    "asset": ["example", "example"], "metric": ["free_cash_flow"] * 2,
    "unit": ["USD_millions"] * 2, "period_type": ["annual"] * 2,
    "period_start": ["2019-01-01"] * 2, "period_end": ["2019-12-31"] * 2,
    "available_at": ["2020-03-01", "2021-03-01"], "value": [100., 80.],
    "source": ["original_filing", "restatement"],
})
historical = ap.fundamentals_asof(facts, "2020-04-01")
print(historical[["asset", "value", "available_at", "source"]])

# El crecimiento previsto es un supuesto explícito del analista.
cash_flows = historical.value.iloc[0] * 1.04 ** np.arange(1, 6)
valuation = ap.discounted_cash_flow(
    cash_flows, .10, terminal_growth=.02, kind="firm",
    net_debt=200, shares_outstanding=10)
print(valuation.summary())
sensitivity = ap.valuation_sensitivity(
    cash_flows, [.08, .10, .12], [.01, .02, .03],
    net_debt=200, shares_outstanding=10)
print(sensitivity)
print("Valor por acción con dividendos:", ap.dividend_discount(2., .10, .03).value_per_share)
```

Cada dato identifica activo, métrica, unidad, tipo de periodo, fin de periodo,
disponibilidad y valor; los flujos también requieren `period_start`. Los tipos son
`instant`, `quarterly`, `annual` y `ttm`. Primero se selecciona la última revisión
disponible de cada intervalo exacto y después el periodo más reciente por
activo/métrica/unidad/tipo. Una revisión posterior de un año antiguo no desplaza
al año más reciente. Las horas sin zona significan UTC; una fecha sola significa
medianoche. Unidades y tipos permanecen separados; duraciones ambiguas generan
errores. Se preserva la procedencia proporcionada, pero no se verifica la fuente,
normalizan taxonomías SEC, convierten acumulados anuales ni construyen flujos TTM.

DCF descuenta flujos al final de cada periodo. `kind="firm"` corresponde a FCFF
descontado al WACC, seguido de la resta de deuda neta. `"equity"` representa FCFE
al coste del capital propio; `"dividend"`, dividendos totales a ese mismo coste.
En esos dos últimos casos no se resta deuda de nuevo. Los vectores de tasas se
capitalizan periodo a periodo. El crecimiento terminal usa permanentemente la
última tasa y exige `-1 < g < r`. Flujos, tasas y acciones deben ser coherentes
en moneda, inflación, escala y periodo. El ejemplo usa dinero y acciones en millones.

`terminal_fraction` muestra la dependencia del valor terminal; las cuadrículas
son escenarios, no intervalos probabilísticos. Las combinaciones inválidas de
tasa y crecimiento conservan su estado. Se mantienen los valores de capital
propio negativos. `fundamental_ratios` calcula múltiplos, márgenes y rendimiento
del flujo libre con entradas comparables explícitas; denominadores no positivos
producen NaN y un estado. Capex es una salida positiva. EV es capitalización +
deuda − efectivo, sin ajustes inferidos de minoritarios o preferentes; ROE usa
el capital contable proporcionado, no su promedio.

## Chartistas y fundamentalistas en un modelo económico

```python
beliefs = ap.simulate_brock_hommes(
    300, slopes=[0., .9, .9, 1.01], biases=[0., .2, -.2, 0.],
    names=["fundamentalist", "optimist", "pessimist", "trend"],
    intensity=90.5, gross_rate=1.01, risk_scale=1., seed=7)
fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
axes[0].plot(beliefs.deviations)
axes[0].set_ylabel("desviación del valor fundamental")
axes[1].plot(beliefs.fractions, label=beliefs.names)
axes[1].set(xlabel="periodo", ylabel="fracción de agentes")
axes[1].legend(ncol=2)
fig.tight_layout()
plt.show()
print(beliefs.to_dataframe().tail(2))
```

Es el modelo de reglas afines de Brock–Hommes con oferta externa nula, valor
fundamental y dividendo esperado constantes y rendimiento bruto libre de riesgo
**R > 1**:

```text
f[h,t] = g[h] * x[t-1] + b[h]
n[h,t] = softmax(intensity * U[h,t-1])
R*x[t] = sum_h n[h,t]*f[h,t] + shock[t]
profit[h,t] = (x[t]-R*x[t-1]) * (g[h]*x[t-2]+b[h]-R*x[t-1]) / risk_scale - cost[h]
U[h,t] = profit[h,t] + memory*U[h,t-1]
```

Las fracciones determinan el precio actual; la aptitud se actualiza después. Las
desviaciones iniciales son `x[-3], x[-2], x[-1]`; la aptitud inicial predeterminada
es su beneficio realizado con aptitud acumulada anterior cero. `initial_fitness`
permite cambiarla. `risk_scale` es riesgo percibido por aversión al riesgo, **no**
la varianza del choque simulado. Los choques explícitos entran en el lado derecho
de la ecuación de equilibrio; `noise_std` y `seed` generan una alternativa reproducible.

Los parámetros ilustran la familia de cuatro tipos descrita por Hommes; no se
afirma que esta inicialización reproduzca una trayectoria caótica digitalizada
de una figura. Costes y memoria son extensiones explícitas. Pendiente y sesgo nulos
definen al fundamentalista, no previsión perfecta. Una divergencia genera un error
con el periodo correspondiente; no se recortan precios. Los precios implícitos
negativos se señalan en la tabla y no deben introducirse silenciosamente en
estrategias que exigen precios positivos. Una simulación acotada no prueba
estabilidad global ni ajuste empírico.

## Validación y fuentes

Las pruebas comparan contabilidad con cálculos manuales y posiciones monetarias
independientes; asignación con soluciones analíticas y una malla densa;
covarianza con productos exteriores explícitos; indicadores con fórmulas escalares;
DCF con valores presentes independientes; y creencias con una recurrencia escalar.
Cambios en datos futuros, revisiones y choques futuros comprueban el uso de
información. El [registro de validación](investment_research_validation.md)
distingue esas pruebas de replicación empírica, ejecución en navegador y publicación.

- Ledoit y Wolf (2004), [contracción de covarianza hacia la identidad](https://www.ledoit.net/ole1_abstract.htm).
- La [implementación RSI de TA-Lib](https://github.com/TA-Lib/ta-lib/blob/main/src/ta_func/ta_RSI.c)
  documenta el suavizado de Wilder; las convenciones de series constantes y EMA
  anteriores son decisiones explícitas de PureMacro.
- Los [materiales de valoración de Damodaran](https://pages.stern.nyu.edu/~adamodar/New_Home_Page/lectures/val.html)
  distinguen valoración de empresa, capital propio y dividendos.
- La [documentación EDGAR de la SEC](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)
  describe una fuente posible; aquí no se implementa un conector SEC en vivo.
- Brock y Hommes (1998), [Heterogeneous beliefs and routes to chaos](https://dare.uva.nl/id/6dd1e171-9295-4300-a4d3-a4cf0144d2ac).
  El orden temporal sigue las ecuaciones 104–111, pp. 48–50, del
  [manuscrito de Hommes](https://cendef.uva.nl/binaries/content/assets/subsites/amsterdam-school-of-economics/amsterdam-school-of-economics-research-institute/cendef/working-papers-2005/chhomwechap2006.pdf).
