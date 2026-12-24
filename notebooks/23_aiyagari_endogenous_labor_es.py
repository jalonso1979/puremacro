# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Aiyagari con Oferta Laboral Endógena — Mercados Incompletos en Equilibrio General
#
# **¿Cómo interactúa la oferta laboral endógena con el ahorro precautorio cuando los hogares ajustan tanto el ahorro como las horas de trabajo?** En el modelo base de Aiyagari (1994), la oferta laboral es inelástica ($h=1$), por lo que los choques de productividad idiosincrásicos se traducen directamente en riesgo de ingreso. Cuando los hogares pueden ajustar sus horas de trabajo $h(a, z)$, los hogares con poca riqueza trabajan más para autoasegurarse contra choques desfavorables (un efecto riqueza negativo en la oferta laboral), mientras que los hogares de alta riqueza consumen más ocio. Este cuaderno resuelve el **modelo de equilibrio general de Aiyagari con oferta laboral endógena** usando `puremacro.vfi.aiyagari_endogenous.solve_aiyagari_endogenous`, demostrando el vaciado de mercado en capital ($K$) y trabajo ($L$).

# %% [markdown]
# ## El método en matemáticas — Elección Laboral Intratemporal y Vaciado de Mercado en EG
#
# Los hogares resuelven:
# $$ V(a, z) = \max_{a' \ge 0, h \in [0, 1]} \left\{ \frac{c^{1-\sigma}}{1-\sigma} - \chi \frac{h^{1+1/\nu}}{1+1/\nu} + \beta \sum_{z'} P(z, z') V(a', z') \right\} $$
# sujeto a:
# $$ c + a' = (1+r)a + w \cdot z \cdot h $$
# La tecnología Cobb-Douglas de las firmas $Y = A K^\alpha L^{1-\alpha}$ determina los precios de los factores:
# $$ r = \alpha A (K/L)^{\alpha - 1} - \delta, \qquad w = (1-\alpha) A (K/L)^\alpha $$
# **Equilibrio General.** Un equilibrio estacionario requiere precios de factores $(r^*, w^*)$ tales que la demanda agregada de capital sea igual a los tenencias de activos agregadas de los hogares $K = \int a \, d\mu(a, z)$ y la demanda agregada de trabajo sea igual a la oferta agregada de trabajo $L = \int z \cdot h(a, z) d\mu(a, z)$.

# %% [markdown]
# ## Configuración — resolviendo el modelo de trabajo endógeno en EG
#
# Resolvemos los precios de factores de equilibrio $(r^*, w^*)$, las funciones de política óptimas $a'(a, z)$ y $h(a, z)$, y las cantidades agregadas $(K^*, L^*)$. La malla de activos debe ser lo bastante larga para que casi ningún hogar llegue a su extremo, `a_max`: una malla corta limita el ahorro, y entonces el capital resulta demasiado bajo y la tasa de interés demasiado alta. El resultado incluye la proporción de hogares en ese extremo, y la función avisa cuando supera 0.1%.

# %%
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

_cwd = Path.cwd()
sys.path.insert(0, str(_cwd if (_cwd / "_nbstyle.py").exists() else _cwd / "notebooks"))
import _nbstyle
_nbstyle.apply_style()

from puremacro.vfi.aiyagari_endogenous import solve_aiyagari_endogenous

# Resolver EG de Aiyagari con oferta laboral endógena
results = solve_aiyagari_endogenous(
    beta=0.95,
    gamma=2.0,
    frisch=0.5,
    chi=1.2,
    alpha=0.36,
    delta=0.08,
    rho_e=0.90,
    sigma_e=0.20,
    Na=200,
    Ne=21,
    a_max=40.0,
    r_guess=0.035
)

r_star = results["r_star"]
w_star = results["w_star"]
K_star = results["K_star"]
L_star = results["L_star"]
grid_a = results["a_grid"]
e_grid = results["e_grid"]
policy_n = results["policy_n"] # Política laboral: forma (Na, Ne)
policy_a = results["policy_a"]

print(f"Tasa de Interés Neta de Equilibrio r*: {r_star:.4f}")
print(f"Tasa de Salario de Equilibrio w*: {w_star:.4f}")
print(f"Capital Agregado K*: {K_star:.4f}")
print(f"Trabajo Agregado L*: {L_star:.4f}")
print(f"Razón Capital-Trabajo K/L: {(K_star / L_star):.4f}")
print(f"Vaciado del mercado |K - K_demanda| / K: {abs(results['excess_demand']) / K_star:.2e}"
      f"  ({results['n_evals']} soluciones del hogar)")
print(f"Hogares en el extremo de la malla de activos: {results['mass_at_a_max']:.1e}")

# Afirmaciones clave
assert r_star < 1/0.95 - 1.0, f"r* debe estar estrictamente por debajo de 1/beta - 1: {r_star}"
assert K_star > 0.0 and L_star > 0.0, "Los factores agregados deben ser positivos"
assert policy_n.shape == (200, 21), "Discrepancia en la forma de la política laboral"
assert results["mass_at_a_max"] < 1e-3, "La malla de activos es demasiado corta: aumenta a_max"

# %% [markdown]
# ## Figura Principal — Reglas de política de oferta laboral endógena n(a, e)
#
# Graficamos la oferta laboral óptima $n(a, e)$ a través de los niveles de riqueza $a$ para diferentes estados de productividad $e$.

# %%
fig, (ax1, ax2) = _nbstyle.figura(1, 2, figsize=(10.5, 4.2))

# Panel Izquierdo: Política laboral endógena n(a, e)
ax1.plot(grid_a, policy_n[:, 0], color=_nbstyle.palette(2)[0], lw=2, label=f"Z Bajo (e = {e_grid[0]:.2f})")
ax1.plot(grid_a, policy_n[:, -1], color=_nbstyle.palette(2)[1], lw=2, label=f"Z Alto (e = {e_grid[-1]:.2f})")
ax1.set_xlabel("Activos Actuales a", color=_nbstyle.TEXTO)
ax1.set_ylabel("Horas de Trabajo n(a, e)", color=_nbstyle.TEXTO)
ax1.set_title("Política de Oferta Laboral Endógena n(a, e)")
ax1.legend(loc="upper right", frameon=True, facecolor=_nbstyle.FONDO, edgecolor=_nbstyle.SPINE)

# Panel Derecho: Política de activos a'(a, e)
ax1_line = np.linspace(0, grid_a[-1], 100)
ax2.plot(ax1_line, ax1_line, linestyle="--", color=_nbstyle.SPINE, alpha=0.6, label="Línea de 45°")
ax2.plot(grid_a, policy_a[:, 0], color=_nbstyle.palette(2)[0], lw=2, label=f"Z Bajo (e = {e_grid[0]:.2f})")
ax2.plot(grid_a, policy_a[:, -1], color=_nbstyle.palette(2)[1], lw=2, label=f"Z Alto (e = {e_grid[-1]:.2f})")
ax2.set_xlabel("Activos Actuales a", color=_nbstyle.TEXTO)
ax2.set_ylabel("Activos Siguiente Periodo a'", color=_nbstyle.TEXTO)
ax2.set_title("Política de Acumulación de Activos a'(a, e)")
ax2.legend(loc="upper left", frameon=True, facecolor=_nbstyle.FONDO, edgecolor=_nbstyle.SPINE)

# %% [markdown]
# **Leyendo el resultado.** Las horas de trabajo $n(a, e)$ disminuyen con la riqueza $a$ debido al efecto riqueza negativo: los hogares más pobres trabajan más horas para amortiguar el riesgo de ingresos, mientras que los hogares más ricos eligen ocio. Entre los hogares con algo de riqueza, los más productivos trabajan más horas, por el efecto sustitución de un salario mayor. Los hogares casi sin riqueza trabajan prácticamente todo su tiempo, sea cual sea su productividad, y los más productivos permanecen en la dotación de tiempo, $n = 1$, hasta activos de cerca de 5. Los saltos de los dos paneles vienen de la solución numérica, no de la economía: los activos del periodo siguiente deben ser un nodo de la malla, y los nodos están a 0.2 uno de otro, un paso grande frente a lo que consumen los menos productivos. En el propio modelo ambas políticas son continuas en la riqueza.

# %% [markdown]
# ## Tu turno — elasticidad de Frisch y capacidad de respuesta del mercado laboral
#
# **Ejercicios.**
# 1. *Básico*: Incrementa la elasticidad de Frisch de `frisch = 0.5` a `frisch = 0.8` (`# ← cambia esto ...`). ¿Se vuelve la oferta laboral más sensible a los niveles de riqueza?
# 2. *Intermedio*: Incrementa el parámetro de desutilidad del trabajo `chi = 2.0` y observa la disminución en la oferta laboral agregada $L^*$.
# 3. *Avanzado*: Compara el capital agregado $K^*$ entre menor y mayor elasticidad de la oferta laboral.

# %%
# Bloque de código Tu turno
frisch_yt = 0.8  # ← cambia esto: prueba 0.8 o 1.0

res_yt = solve_aiyagari_endogenous(
    beta=0.95,
    gamma=2.0,
    frisch=frisch_yt,
    chi=1.2,
    alpha=0.36,
    delta=0.08,
    rho_e=0.90,
    sigma_e=0.20,
    Na=200,
    Ne=21,
    a_max=40.0
)

print(f"Nueva Elasticidad de Frisch frisch = {frisch_yt:.2f}")
print(f"Nuevo r* de Equilibrio: {res_yt['r_star']:.4f}")
print(f"Nuevo Trabajo Agregado L*: {res_yt['L_star']:.4f}")

# Afirmación válida para el valor por defecto
assert res_yt["K_star"] > 0.0, "El capital agregado debe ser positivo"

# %% [markdown]
# ## ¿Qué tan exhaustivo es esto?
#
# `puremacro.vfi.aiyagari_endogenous` proporciona el resolvedor de mercados incompletos de EG con optimización laboral intratemporal flexible, conectándose directamente con modelos Nuevos Keynesianos de Agentes Heterogéneos (HANK) y rutinas de distribución en `puremacro.vfi`.
