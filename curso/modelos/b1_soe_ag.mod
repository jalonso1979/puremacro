// ==============================================================================
// b1_soe_ag.mod
// ==============================================================================
// Macroeconomía Avanzada (MAV) - ITAM, Otoño 2026
// Mazo B1: Choques Transitorios vs. Choques de Tendencia (Aguiar & Gopinath, 2007)
//
// Descripción:
//   SOE-RBC estacionarizada respecto a la tendencia estocástica Gamma_t = e^{g_t} Gamma_{t-1}.
//   Variables normalizadas: (y, c, i, tb, w, ca) = X_t / Gamma_{t-1}, mientras
//   que (k, d) = X_t / Gamma_t, de modo que:
//       exp(g_t) * k_t = (1 - delta) * k_{t-1} + i_t,
//       exp(g_t) * d_t = (1 + r_{t-1}) * d_{t-1} - tb_t,
//       lam_t = beta * (1 + r_t) * exp(-sigma * g_t) * lam_{t+1},
//   con 1 + r^* = exp(sigma * g_bar) / beta y cierre EDEIR (psi_d = 0.001).
//
// Calibraciones B1 (Emergente por defecto; Desarrollada vía params/sigma):
//   - Emergente (defecto): rho_g = 0.72, phi_k = 3.5, e_z = 0.004, e_g = 0.006
//       => FEVD_eg(1): y=50.2%, c=79.2%, tby=98.3%; HP poblacional de niveles: sig_c/sig_y=1.034
//   - Desarrollada: params={"rho_g": 0.01, "phi_k": 2.0}, sigma={"e_z": 0.008, "e_g": 0.002}
//       => FEVD_eg(1): y=2.7%, c=3.3%, tby=0.2%; HP poblacional de niveles: sig_c/sig_y=0.713
//
// Reconstrucción de niveles logarítmicos para filtro HP(1600):
//   log Y_t = log(y_ss) + dy_t/y_ss + sum_{s=0}^{t-1} g_s.
//
// Referencia: Aguiar, M. y Gopinath, G. (2007), "Emerging Market Business Cycles:
//   The Cycle Is the Trend", Journal of Political Economy, 115(1), 69-102.
// ==============================================================================

var
    y       // Producto normalizado por Gamma_{t-1}
    c       // Consumo normalizado por Gamma_{t-1}
    k       // Capital al final de t normalizado por Gamma_t
    i       // Inversión bruta normalizada por Gamma_{t-1}
    l       // Horas trabajadas
    w       // Salario real normalizado por Gamma_{t-1}
    rk      // Producto marginal del capital (tasa bruta estacionaria)
    q       // Q marginal de Tobin
    r       // Tasa de interés real país
    d       // Deuda externa neta al final de t normalizada por Gamma_t
    tb      // Balanza comercial normalizada por Gamma_{t-1}
    tby     // Razón balanza comercial a PIB (tb / y)
    ca      // Cuenta corriente normalizada por Gamma_{t-1}: d_{t-1} - exp(g_t)*d_t
    lam     // Utilidad marginal del consumo normalizada (GHH)
    g       // Tasa de crecimiento de la tendencia laboral Gamma_t / Gamma_{t-1}
    z       // Productividad transitoria (log TFP estacionaria)
;

varexo
    e_z     // Innovación tecnológica transitoria
    e_g     // Innovación a la tasa de crecimiento tendencial
;

parameters
    alpha       // Participación del capital en el ingreso
    beta        // Factor de descuento subjetivo
    delta       // Tasa de depreciación del capital
    sigma       // Aversión al riesgo CRRA sobre la cesta GHH
    omega_ell   // Curvatura GHH de horas
    l_ss        // Horas objetivo en estado estacionario
    g_bar       // Tasa media de crecimiento trimestral en senda balanceada
    dy_ss       // Razón deuda externa a PIB trimestral en estado estacionario
    phi_k       // Costo cuadrático de ajuste del capital
    psi_d       // Elasticidad de la prima de riesgo respecto a la deuda normalizada
    rho_z       // Persistencia AR(1) del choque transitorio
    rho_g       // Persistencia AR(1) del crecimiento tendencial
;

alpha     = 0.33;
beta      = 0.99;
delta     = 0.025;
sigma     = 2.0;
omega_ell = 1.6;
l_ss      = 1/3;
g_bar     = 0.006;
dy_ss     = 0.40;
phi_k     = 3.5;
psi_d     = 0.001;
rho_z     = 0.94;
rho_g     = 0.72;

model;
    # r_star  = exp(sigma * g_bar) / beta - 1;
    # rk_ss   = r_star + delta;
    # g_f     = exp(g_bar);
    # delta_g = g_f - 1 + delta;
    # k_y     = alpha / rk_ss;
    # y_ss    = g_f * l_ss * k_y^(alpha / (1 - alpha));
    # d_ss    = dy_ss * y_ss;
    # w_ss    = (1 - alpha) * y_ss / l_ss;
    # psi_ell = w_ss / (l_ss^(omega_ell - 1));

    [name='Utilidad marginal del consumo normalizada (preferencias GHH)']
    lam = (c - psi_ell * l^omega_ell / omega_ell)^(-sigma);

    [name='Ecuación de Euler normalizada para deuda externa']
    lam = beta * (1 + r) * exp(-sigma * g) * lam(+1);

    [name='Ecuación de Euler del capital normalizada (q de Tobin)']
    q * lam = beta * exp(-sigma * g) * lam(+1) * (
        rk(+1) + (1 - delta) * q(+1)
        + phi_k * (i(+1) / k - delta_g) * (i(+1) / k)
        - 0.5 * phi_k * (i(+1) / k - delta_g)^2
    );

    [name='Q marginal de Tobin']
    q = 1 + phi_k * (i / k(-1) - delta_g);

    [name='Oferta intratemporal de trabajo GHH']
    psi_ell * l^(omega_ell - 1) = w;

    [name='Función de producción Cobb-Douglas con crecimiento tendencial']
    y = exp(z) * k(-1)^alpha * (exp(g) * l)^(1 - alpha);

    [name='Producto marginal del capital']
    rk = alpha * y / k(-1);

    [name='Salario real competitivo normalizado']
    w = (1 - alpha) * y / l;

    [name='Ley de movimiento del capital normalizado']
    exp(g) * k = (1 - delta) * k(-1) + i;

    [name='Cierre estacionario EDEIR en deuda normalizada']
    r = r_star + psi_d * (exp(d - d_ss) - 1);

    [name='Balanza comercial normalizada']
    tb = y - c - i - 0.5 * phi_k * (i / k(-1) - delta_g)^2 * k(-1);

    [name='Evolución de la deuda externa normalizada']
    exp(g) * d = (1 + r(-1)) * d(-1) - tb;

    [name='Razón balanza comercial a PIB']
    tby = tb / y;

    [name='Cuenta corriente normalizada']
    ca = d(-1) - exp(g) * d;

    [name='Proceso AR(1) del crecimiento tendencial']
    g = (1 - rho_g) * g_bar + rho_g * g(-1) + e_g;

    [name='Proceso AR(1) de la productividad transitoria']
    z = rho_z * z(-1) + e_z;
end;

steady_state_model;
    r       = exp(sigma * g_bar) / beta - 1;
    rk      = r + delta;
    g       = g_bar;
    g_f_val     = exp(g_bar);
    k_y_val     = alpha / rk;
    y       = g_f_val * l_ss * k_y_val^(alpha / (1 - alpha));
    k       = k_y_val * y;
    i       = (g_f_val - 1 + delta) * k;
    d       = dy_ss * y;
    tb      = (1 + r - g_f_val) * d;
    c       = y - i - tb;
    l       = l_ss;
    w       = (1 - alpha) * y / l;
    q       = 1.0;
    tby     = tb / y;
    ca      = (1 - g_f_val) * d;
    psi_val = w / (l^(omega_ell - 1));
    lam     = (c - psi_val * l^omega_ell / omega_ell)^(-sigma);
    z       = 0.0;
end;

shocks;
    var e_z; stderr 0.004;
    var e_g; stderr 0.006;
end;

steady;
check;
stoch_simul(order=1, irf=40, hp_filter=1600);
