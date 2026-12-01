// ==============================================================================
// b1_inv_adj_unc.mod
// ==============================================================================
// Macroeconomía Avanzada (MAV) - ITAM, Otoño 2026
// Mazo B1: Costos de Ajuste de la Inversión (CEE, 2005) con Choques a la
// Incertidumbre de la PTF (Volatilidad Estocástica, Perturbación de 3er Orden)
//
// Descripción:
//   Misma economía que b1_inv_adj.mod, pero con volatilidad variable de la PTF:
//       a_t = rho_a * a_{t-1} - 0.5 * sigma_a^2 * exp(2 * v_{t-1}) + sigma_a * exp(v_{t-1}) * e_{a,t},
//       v_t = rho_v * v_{t-1} + sigma_v * e_{v,t}.
//   (El término -0.5*sigma_a^2*(exp(2*v)-1) preserva E_{t-1}[exp(a_t)] = exp(rho_a*a_{t-1})
//   cuando se analiza un aumento puro de dispersión que conserva la media.)
//   Se resuelve a tercer orden con pruning (Andreasen et al., 2018) para obtener
//   GIRFs ante un choque de incertidumbre e_v y su peso en la varianza.
// ==============================================================================

var
    y       // Producto agregado
    c       // Consumo
    k       // Stock de capital al final del período t
    i       // Inversión bruta
    l       // Horas trabajadas
    w       // Salario real
    rk      // Producto marginal del capital
    q       // Q marginal de Tobin
    a       // Productividad total de los factores (log TFP)
    v       // Log-volatilidad de la innovación de PTF
;

varexo
    e_a     // Innovación estandarizada de nivel de PTF ~ N(0,1)
    e_v     // Innovación estandarizada de incertidumbre ~ N(0,1)
;

parameters
    alpha   // Participación del capital
    beta    // Factor de descuento
    delta   // Depreciación trimestral
    sigma   // Aversión relativa al riesgo CRRA
    nu      // Curvatura de desutilidad del ocio KPR
    l_ss    // Horas objetivo en estado estacionario
    phi_i   // Curvatura del costo de ajuste de inversión CEE
    rho_a   // Persistencia AR(1) de la PTF
    rho_v   // Persistencia AR(1) de la log-volatilidad
    sigma_a // Desviación estándar base de la innovación de PTF
    sigma_v // Desviación estándar de la innovación de volatilidad
;

alpha   = 0.33;
beta    = 0.99;
delta   = 0.025;
sigma   = 2.0;
nu      = 1.0;
l_ss    = 1/3;
phi_i   = 2.5;
rho_a   = 0.95;
rho_v   = 0.75;
sigma_a = 0.007;
sigma_v = 0.35;

model;
    # rk_ss = 1/beta - 1 + delta;
    # k_y   = alpha / rk_ss;
    # y_ss  = l_ss * k_y^(alpha / (1 - alpha));
    # k_ss  = k_y * y_ss;
    # i_ss  = delta * k_ss;
    # c_ss  = y_ss - i_ss;
    # w_ss  = (1 - alpha) * y_ss / l_ss;
    # mu    = w_ss * (1 - l_ss)^nu / (c_ss^sigma);

    [name='Ecuación de Euler del capital (q de Tobin)']
    q * c^(-sigma) = beta * c(+1)^(-sigma) * (rk(+1) + (1 - delta) * q(+1));

    [name='Condición de optimalidad de la inversión CEE (2005)']
    1 = q * (1 - 0.5 * phi_i * (i / i(-1) - 1)^2 - phi_i * (i / i(-1) - 1) * (i / i(-1)))
        + beta * (c / c(+1))^sigma * q(+1) * phi_i * (i(+1) / i - 1) * (i(+1) / i)^2;

    [name='Oferta intratemporal de trabajo']
    mu * (1 - l)^(-nu) * c^sigma = w;

    [name='Función de producción Cobb-Douglas']
    y = exp(a) * k(-1)^alpha * l^(1 - alpha);

    [name='Producto marginal del capital']
    rk = alpha * y / k(-1);

    [name='Salario real competitivo']
    w = (1 - alpha) * y / l;

    [name='Ley de movimiento del capital con costo de ajuste en inversión']
    k = (1 - delta) * k(-1) + (1 - 0.5 * phi_i * (i / i(-1) - 1)^2) * i;

    [name='Restricción agregada de recursos']
    c + i = y;

    [name='PTF con volatilidad estocástica (conserva media condicional en niveles)']
    a = rho_a * a(-1) - 0.5 * sigma_a^2 * (exp(2 * v(-1)) - 1) + sigma_a * exp(v(-1)) * e_a;

    [name='Log-volatilidad AR(1)']
    v = rho_v * v(-1) + sigma_v * e_v;
end;

steady_state_model;
    rk  = 1/beta - 1 + delta;
    k_y_val = alpha / rk;
    y   = l_ss * k_y_val^(alpha / (1 - alpha));
    k   = k_y_val * y;
    i   = delta * k;
    c   = y - i;
    l   = l_ss;
    w   = (1 - alpha) * y / l;
    q   = 1.0;
    a   = 0.0;
    v   = 0.0;
end;

shocks;
    var e_a; stderr 1.0;
    var e_v; stderr 1.0;
end;

stoch_simul(order=3, pruning, irf=20);
