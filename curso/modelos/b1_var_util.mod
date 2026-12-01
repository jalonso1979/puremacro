// ==============================================================================
// b1_var_util.mod
// ==============================================================================
// Macroeconomía Avanzada (MAV) - ITAM, Otoño 2026
// Mazo B1: Utilización Variable del Capital (Burnside-Eichenbaum-Rebelo / Basu-Kimball, 1997)
//
// Descripción:
//   El capital efectivo en producción es u_t * k_{t-1}, con costo de depreciación
//   isoelástico:
//       delta(u_t) = delta_0 + (delta_1 / omega) * u_t^omega,   omega = 1 + psi_u.
//   La calibración normaliza u_ss = 1 y delta(1) = delta = 0.025 fijando
//   delta_1 = r^k_ss = 1/beta - 1 + delta y delta_0 = delta - delta_1 / omega.
//   La elasticidad de utilización es psi_u = u * delta''(1) / delta'(1) = omega - 1.
//
// Parametrizaciones B1 (vía load_mod(..., params={...})):
//   - Defecto Basu-Kimball / CEE: psi_u = 1.0      (omega = 2.0)
//   - Costo puro sin intercepto:  psi_u = 0.404040 (delta_0 = 0, r^k_ss/delta - 1)
//   - Examen computacional MAV:   psi_u = 0.33
//
// Referencias: Burnside, Eichenbaum y Rebelo (1995); Basu y Kimball (1997).
// ==============================================================================

var
    y       // Producto agregado
    c       // Consumo
    k       // Stock de capital instalado al final del período t
    i       // Inversión bruta
    l       // Horas trabajadas
    u       // Tasa de utilización del capital (u_ss = 1)
    w       // Salario real
    rk      // Producto marginal por unidad de capital efectivo (u_t * k_{t-1})
    deltau  // Tasa de depreciación endógena delta(u_t)
    a       // Productividad total de los factores (log TFP)
;

varexo
    e_a     // Innovación tecnológica
;

parameters
    alpha   // Participación del capital en el ingreso
    beta    // Factor de descuento subjetivo
    delta   // Tasa de depreciación objetivo en estado estacionario (u_ss = 1)
    nu      // Curvatura de desutilidad del ocio KPR (nu = 1 equivale a log(1-l))
    l_ss    // Horas objetivo en estado estacionario
    psi_u   // Elasticidad del costo marginal de utilización: psi_u = omega - 1
    rho_a   // Persistencia AR(1) de la TFP
;

alpha = 0.33;
beta  = 0.99;
delta = 0.025;
nu    = 1.0;
l_ss  = 1/3;
psi_u = 1.0;
rho_a = 0.95;

model;
    // Parámetros derivados del costo isoelástico y calibración del estado estacionario
    # omega   = 1 + psi_u;
    # rk_ss   = 1/beta - 1 + delta;
    # delta_1 = rk_ss;
    # delta_0 = delta - delta_1 / omega;
    # k_y     = alpha / rk_ss;
    # y_ss    = l_ss * k_y^(alpha / (1 - alpha));
    # k_ss    = k_y * y_ss;
    # i_ss    = delta * k_ss;
    # c_ss    = y_ss - i_ss;
    # w_ss    = (1 - alpha) * y_ss / l_ss;
    # mu      = w_ss * (1 - l_ss)^nu / c_ss;

    [name='Ecuación de Euler del consumo y capital']
    1/c = beta / c(+1) * (1 - deltau(+1) + u(+1) * rk(+1));

    [name='Elección óptima de utilización del capital']
    delta_1 * u^(omega - 1) = rk;

    [name='Oferta intratemporal de trabajo']
    mu * (1 - l)^(-nu) * c = w;

    [name='Función de producción con capital efectivo']
    y = exp(a) * (u * k(-1))^alpha * l^(1 - alpha);

    [name='Producto marginal de los servicios de capital']
    rk = alpha * y / (u * k(-1));

    [name='Salario real competitivo']
    w = (1 - alpha) * y / l;

    [name='Función de depreciación endógena']
    deltau = delta_0 + (delta_1 / omega) * u^omega;

    [name='Ley de movimiento del capital']
    i = k - (1 - deltau) * k(-1);

    [name='Restricción agregada de recursos']
    c + i = y;

    [name='Proceso AR(1) de la TFP']
    a = rho_a * a(-1) + e_a;
end;

steady_state_model;
    u      = 1.0;
    deltau = delta;
    rk     = 1/beta - 1 + delta;
    k_y_val    = alpha / rk;
    y      = l_ss * k_y_val^(alpha / (1 - alpha));
    k      = k_y_val * y;
    i      = delta * k;
    c      = y - i;
    l      = l_ss;
    w      = (1 - alpha) * y / l;
    a      = 0;
end;

shocks;
    var e_a; stderr 0.007;
end;

stoch_simul(order=1, irf=40, hp_filter=1600);
