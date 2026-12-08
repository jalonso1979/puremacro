// ==============================================================================
// b1_labor_hoarding.mod
// ==============================================================================
// Macroeconomía Avanzada (MAV) - ITAM, Otoño 2026
// Mazo B1: Retención de Mano de Obra (Labor Hoarding) y Semana del Capital
// (Burnside, Eichenbaum y Rebelo, 1993)
//
// Descripción:
//   El empleo n_{t-1} se decide un trimestre antes de observar la innovación a_t.
//   Al realizarse el choque, la empresa ajusta la jornada h_t y el esfuerzo s_t
//   (labor hoarding) sobre la plantilla ya contratada:
//       y_t = exp(a_t) * (h_t / h_ss)^psi * k_{t-1}^alpha * (n_{t-1} * h_t * s_t)^(1 - alpha).
//   Las horas pagadas observadas son l_t = n_{t-1} * h_t y la productividad media
//   medida es prod_obs = y_t / l_t, distinta del choque tecnológico puro exp(a_t).
//
// Referencia: Burnside, C., Eichenbaum, M. y Rebelo, S. (1993), "Labor Hoarding
//   and the Business Cycle", Journal of Political Economy, 101(2), 245-273.
// ==============================================================================

var
    y         // Producto agregado
    c         // Consumo
    k         // Stock de capital al final del período t
    i         // Inversión bruta
    n         // Empleo contratado en t para operar en t+1 (predeterminado en t)
    h         // Jornada por trabajador (margen intensivo)
    s         // Esfuerzo por hora trabajada (labor hoarding)
    l         // Horas totales pagadas observadas: n(-1) * h
    w         // Salario real por hora pagada
    rk        // Renta del capital
    prod_obs  // Productividad laboral observada y / l
    kl_eff    // Razón capital efectivo / trabajo efectivo: ((h/h_ss)^psi*k(-1))^(...) o servicios k / (l*s)
    a         // Productividad total de los factores (log TFP)
;

varexo
    e_a       // Innovación tecnológica
;

parameters
    alpha     // Participación del capital
    beta      // Factor de descuento subjetivo
    delta     // Depreciación trimestral
    n_ss      // Empleo estacionario
    h_ss      // Jornada estacionaria
    s_ss      // Esfuerzo estacionario (normalizado a 1)
    sigma_e   // Inverso elasticidad extensiva del empleo
    sigma_h   // Curvatura de jornada por trabajador
    sigma_s   // Curvatura del esfuerzo por hora
    psi       // Elasticidad de semana laboral del capital respecto a h
    rho_a     // Persistencia AR(1) de la PTF
;

alpha   = 0.33;
beta    = 0.99;
delta   = 0.025;
n_ss    = 2/3;
h_ss    = 0.5;
s_ss    = 1.0;
sigma_e = 0.5;
sigma_h = 2.0;
sigma_s = 1.5;
psi     = 0.33;
rho_a   = 0.95;

model;
    # l_ss  = n_ss * h_ss;
    # rk_ss = 1/beta - 1 + delta;
    # k_y   = alpha / rk_ss;
    # y_ss  = l_ss * s_ss * k_y^(alpha / (1 - alpha));
    # k_ss  = k_y * y_ss;
    # i_ss  = delta * k_ss;
    # c_ss  = y_ss - i_ss;
    # w_ss  = (1 - alpha) * y_ss / l_ss;
    # d_wk  = 1 + psi / (1 - alpha);
    # psi_s = w_ss * h_ss / c_ss;
    # psi_h = d_wk * w_ss * h_ss / c_ss;
    # psi_e = w_ss * h_ss / c_ss - psi_h / (1 + sigma_h) - psi_s / (1 + sigma_s);

    [name='Ecuación de Euler del consumo']
    1/c = beta / c(+1) * (1 - delta + rk(+1));

    [name='Margen de esfuerzo (labor hoarding intratrimestral)']
    psi_s * (s / s_ss)^sigma_s = ((1 - alpha) * y / (n(-1) * s)) / c;

    [name='Margen intensivo (jornada y semana laboral del capital)']
    psi_h * (h / h_ss)^sigma_h = d_wk * ((1 - alpha) * y / (n(-1) * h)) * h_ss / c;

    [name='Margen extensivo predeterminado (empleo elegido antes de a_{t+1})']
    psi_e * (n / n_ss)^sigma_e
      + (psi_h / (1 + sigma_h)) * (h(+1) / h_ss)^(1 + sigma_h)
      + (psi_s / (1 + sigma_s)) * (s(+1) / s_ss)^(1 + sigma_s)
      = ((1 - alpha) * y(+1) / (n * c(+1)));

    [name='Horas totales pagadas']
    l = n(-1) * h;

    [name='Función de producción con semana del capital y esfuerzo']
    y = exp(a) * k(-1)^alpha * (h / h_ss)^psi * (n(-1) * h * s)^(1 - alpha);

    [name='Producto marginal del capital']
    rk = alpha * y / k(-1);

    [name='Salario real por hora pagada']
    w = (1 - alpha) * y / l;

    [name='Productividad laboral medida (y / l)']
    prod_obs = y / l;

    [name='Servicios de capital por hora efectiva']
    kl_eff = (h / h_ss)^(psi / alpha) * k(-1) / (l * s);

    [name='Ley de movimiento del capital']
    i = k - (1 - delta) * k(-1);

    [name='Restricción agregada de recursos']
    c + i = y;

    [name='Proceso AR(1) de la PTF']
    a = rho_a * a(-1) + e_a;
end;

steady_state_model;
    n        = n_ss;
    h        = h_ss;
    s        = s_ss;
    l        = n * h;
    rk       = 1/beta - 1 + delta;
    k_y_val  = alpha / rk;
    y        = l * s * k_y_val^(alpha / (1 - alpha));
    k        = k_y_val * y;
    i        = delta * k;
    c        = y - i;
    w        = (1 - alpha) * y / l;
    prod_obs = y / l;
    kl_eff   = k / (l * s);
    a        = 0.0;
end;

shocks;
    var e_a; stderr 0.007;
end;

stoch_simul(order=1, irf=40, hp_filter=1600);
