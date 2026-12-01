// ==============================================================================
// b1_inv_adj.mod
// ==============================================================================
// Macroeconomía Avanzada (MAV) - ITAM, Otoño 2026
// Mazo B1: Costos de Ajuste de la Inversión (Christiano, Eichenbaum & Evans, 2005)
//
// Descripción:
//   La acumulación de capital penaliza cambios en la tasa de inversión:
//       k_t = (1 - delta) * k_{t-1} + [1 - (phi_i / 2) * (i_t / i_{t-1} - 1)^2] * i_t.
//   A diferencia de los costos de ajuste sobre el capital, esta formulación
//   genera respuestas en forma de joroba (hump-shaped) en la inversión
//   (pico en h=6 trimestres con phi_i = 2.5) junto con variaciones en q de Tobin.
//
// Referencias: Christiano, Eichenbaum y Evans (2005), JPE;
//   Justiniano, Primiceri y Tambalotti (2010).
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
;

varexo
    e_a     // Innovación tecnológica
;

parameters
    alpha   // Participación del capital en el ingreso
    beta    // Factor de descuento subjetivo
    delta   // Tasa de depreciación del capital
    nu      // Curvatura de desutilidad del ocio KPR
    l_ss    // Horas objetivo en estado estacionario
    phi_i   // Curvatura del costo de ajuste de la inversión S''(1) = phi_i
    rho_a   // Persistencia AR(1) de la TFP
;

alpha = 0.33;
beta  = 0.99;
delta = 0.025;
nu    = 1.0;
l_ss  = 1/3;
phi_i = 2.5;
rho_a = 0.95;

model;
    # rk_ss = 1/beta - 1 + delta;
    # k_y   = alpha / rk_ss;
    # y_ss  = l_ss * k_y^(alpha / (1 - alpha));
    # k_ss  = k_y * y_ss;
    # i_ss  = delta * k_ss;
    # c_ss  = y_ss - i_ss;
    # w_ss  = (1 - alpha) * y_ss / l_ss;
    # mu    = w_ss * (1 - l_ss)^nu / c_ss;

    [name='Ecuación de Euler del capital (q de Tobin)']
    q / c = beta / c(+1) * (rk(+1) + (1 - delta) * q(+1));

    [name='Condición de optimalidad de la inversión CEE (2005)']
    1 = q * (1 - 0.5 * phi_i * (i / i(-1) - 1)^2 - phi_i * (i / i(-1) - 1) * (i / i(-1)))
        + beta * (c / c(+1)) * q(+1) * phi_i * (i(+1) / i - 1) * (i(+1) / i)^2;

    [name='Oferta intratemporal de trabajo']
    mu * (1 - l)^(-nu) * c = w;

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

    [name='Proceso AR(1) de la TFP']
    a = rho_a * a(-1) + e_a;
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
end;

shocks;
    var e_a; stderr 0.007;
end;

stoch_simul(order=1, irf=40, hp_filter=1600);
