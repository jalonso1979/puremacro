// ==============================================================================
// b1_soe_sgu.mod
// ==============================================================================
// Macroeconomía Avanzada (MAV) - ITAM, Otoño 2026
// Mazo B1: Economía Pequeña y Abierta Canónica (Schmitt-Grohé & Uribe, 2003)
//
// Descripción:
//   RBC de economía pequeña y abierta con preferencias GHH (eliminan el efecto
//   riqueza en la oferta laboral), costos de ajuste de capital (phi_k = 0.5)
//   y cierre estacionario mediante prima de riesgo elástica a la deuda externa
//   (EDEIR):
//       r_t = r^* + psi_d * (exp(d_t - d_ss) - 1),   r^* = 1/beta - 1.
//   Reporta balanza comercial (tb), razón tb/y (tby), cuenta corriente (ca)
//   y tasa de interés país (r).
//
// Referencia: Schmitt-Grohé, S. y Uribe, M. (2003), "Closing Small Open Economy
//   Models", Journal of International Economics, 61(1), 163-185.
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
    r       // Tasa de interés real enfrentada por el país
    d       // Deuda externa neta al final del período t
    tb      // Balanza comercial (exportaciones netas)
    tby     // Razón balanza comercial a PIB (tb / y)
    ca      // Cuenta corriente (d_{t-1} - d_t = tb_t - r_{t-1} d_{t-1})
    lam     // Utilidad marginal del consumo (GHH)
    a       // Productividad total de los factores (log TFP)
;

varexo
    e_a     // Innovación tecnológica
;

parameters
    alpha       // Participación del capital en el ingreso
    beta        // Factor de descuento subjetivo (determina r* = 1/beta - 1)
    delta       // Tasa de depreciación del capital
    sigma       // Aversión al riesgo CRRA sobre la cesta GHH
    omega_ell   // Curvatura GHH de horas (elasticidad de Frisch = 1/(omega_ell - 1))
    l_ss        // Horas objetivo en estado estacionario
    dy_ss       // Razón deuda externa a PIB trimestral objetivo en estado estacionario
    psi_d       // Elasticidad de la prima de riesgo respecto a la deuda externa
    phi_k       // Costo cuadrático de ajuste del capital
    rho_a       // Persistencia AR(1) de la TFP
;

alpha     = 0.33;
beta      = 0.99;
delta     = 0.025;
sigma     = 2.0;
omega_ell = 1.6;
l_ss      = 1/3;
dy_ss     = 0.40;
psi_d     = 0.002;
phi_k     = 5.3;
rho_a     = 0.95;

model;
    # r_star  = 1/beta - 1;
    # rk_ss   = r_star + delta;
    # k_y     = alpha / rk_ss;
    # y_ss    = l_ss * k_y^(alpha / (1 - alpha));
    # d_ss    = dy_ss * y_ss;
    # w_ss    = (1 - alpha) * y_ss / l_ss;
    # psi_ell = w_ss / (l_ss^(omega_ell - 1));

    [name='Utilidad marginal del consumo (preferencias GHH)']
    lam = (c - psi_ell * l^omega_ell / omega_ell)^(-sigma);

    [name='Ecuación de Euler para deuda externa']
    lam = beta * (1 + r) * lam(+1);

    [name='Ecuación de Euler del capital (q de Tobin)']
    q * lam = beta * lam(+1) * (
        rk(+1) + (1 - delta) * q(+1)
        + phi_k * (i(+1) / k - delta) * (i(+1) / k)
        - 0.5 * phi_k * (i(+1) / k - delta)^2
    );

    [name='Q marginal de Tobin']
    q = 1 + phi_k * (i / k(-1) - delta);

    [name='Oferta intratemporal de trabajo GHH (sin efecto riqueza)']
    psi_ell * l^(omega_ell - 1) = w;

    [name='Función de producción Cobb-Douglas']
    y = exp(a) * k(-1)^alpha * l^(1 - alpha);

    [name='Producto marginal del capital']
    rk = alpha * y / k(-1);

    [name='Salario real competitivo']
    w = (1 - alpha) * y / l;

    [name='Ley de movimiento del capital']
    i = k - (1 - delta) * k(-1);

    [name='Cierre estacionario EDEIR: tasa de interés elástica a la deuda']
    r = r_star + psi_d * (exp(d - d_ss) - 1);

    [name='Balanza comercial neta de consumo, inversión y costos de ajuste']
    tb = y - c - i - 0.5 * phi_k * (i / k(-1) - delta)^2 * k(-1);

    [name='Evolución de la deuda externa neta']
    d = (1 + r(-1)) * d(-1) - tb;

    [name='Razón balanza comercial a PIB']
    tby = tb / y;

    [name='Cuenta corriente']
    ca = d(-1) - d;

    [name='Proceso AR(1) de la TFP']
    a = rho_a * a(-1) + e_a;
end;

steady_state_model;
    r       = 1/beta - 1;
    rk      = r + delta;
    k_y_val     = alpha / rk;
    y       = l_ss * k_y_val^(alpha / (1 - alpha));
    k       = k_y_val * y;
    i       = delta * k;
    d       = dy_ss * y;
    tb      = r * d;
    c       = y - i - tb;
    l       = l_ss;
    w       = (1 - alpha) * y / l;
    q       = 1.0;
    tby     = tb / y;
    ca      = 0.0;
    psi_val = w / (l^(omega_ell - 1));
    lam     = (c - psi_val * l^omega_ell / omega_ell)^(-sigma);
    a       = 0.0;
end;

shocks;
    var e_a; stderr 0.00846;
end;

steady;
check;
stoch_simul(order=1, irf=40, hp_filter=1600);
