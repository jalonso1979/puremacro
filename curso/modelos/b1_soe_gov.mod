// ==============================================================================
// b1_soe_gov.mod
// ==============================================================================
// Macroeconomía Avanzada (MAV) - ITAM, Otoño 2026
// Mazo B1: Economía Pequeña y Abierta con Bloque Fiscal y Hogares HtM (TANK-SOE)
//
// Descripción:
//   SOE-RBC con preferencias KPR separables (sigma=1, nu=1), costos de ajuste
//   del capital (phi_k=2.0), cierre EDEIR (psi_d=0.002), regla fiscal con deuda
//   pública bg y fracción varphi_h de hogares hand-to-mouth (HtM) con estado
//   estacionario simétrico (c_r = c_h, l_r = l_h = 1/3).
//   Tanto Ricardianos como HtM resuelven su CPO laboral individual:
//       mu * (1 - l_{it})^{-nu} * c_{it}^sigma = w_t,   i in {r, h}.
//   Las innovaciones e_g y e_tau están normalizadas en porcentaje del PIB (y_ss):
//     - e_tau = 0.01 => recorte tributario de suma alzada de 1% del PIB.
//     - e_g   = 0.01 => expansión de gasto público de 1% del PIB.
//
// Parámetros de los experimentos fiscales (vía load_mod(..., params={...})):
//   - varphi_h: fracción de hogares HtM (0 = todos ricardianos; 0.4 por omisión).
//   - phi_g: parte del gasto adicional que se cobra en impuestos del mismo trimestre
//     (1 por omisión; 0 = financiado con deuda). phi_b: respuesta de los impuestos a la deuda.
//
// Referencias: Galí, López-Salido y Vallés (2007); Mankiw (2000).
// ==============================================================================

var
    y       // Producto agregado
    c       // Consumo agregado
    c_r     // Consumo por hogar ricardiano
    c_h     // Consumo por hogar hand-to-mouth (HtM)
    l       // Horas trabajadas agregadas
    l_r     // Horas por hogar ricardiano
    l_h     // Horas por hogar HtM
    k       // Stock de capital al final del período t
    i       // Inversión bruta
    w       // Salario real
    rk      // Producto marginal del capital
    q       // Q marginal de Tobin
    r       // Tasa de interés real país
    d       // Deuda externa neta al final del período t
    tb      // Balanza comercial
    tby     // Razón balanza comercial a PIB (tb / y)
    ca      // Cuenta corriente (d_{t-1} - d_t)
    g       // Gasto público
    tax     // Impuestos de suma alzada por hogar
    bg      // Deuda pública interna
    u_tau   // Impulso transitorio de recorte tributario (en unidades de PIB)
    a       // Productividad total de los factores (log TFP)
;

varexo
    e_a     // Innovación tecnológica (TFP)
    e_g     // Innovación de gasto público (% del PIB de estado estacionario)
    e_tau   // Innovación de recorte tributario (% del PIB de estado estacionario)
;

parameters
    alpha       // Participación del capital en el ingreso
    beta        // Factor de descuento subjetivo
    delta       // Tasa de depreciación del capital
    sigma       // Inverso de la elasticidad de sustitución intertemporal (KPR = 1)
    nu          // Curvatura de desutilidad del ocio KPR
    l_ss        // Horas objetivo en estado estacionario
    varphi_h    // Fracción de hogares hand-to-mouth (0 = Ricardiano; 0.4 = TANK)
    dy_ss       // Razón deuda externa a PIB trimestral objetivo en estado estacionario
    gy_ss       // Razón gasto público a PIB objetivo en estado estacionario
    phi_k       // Costo cuadrático de ajuste del capital
    psi_d       // Elasticidad de la prima de riesgo respecto a la deuda externa
    phi_g       // Financiamiento tributario contemporáneo de dG (regla fiscal)
    phi_b       // Elasticidad de los impuestos respecto a la deuda pública pasada
    rho_a       // Persistencia AR(1) de la TFP
    rho_g       // Persistencia AR(1) del gasto público
    rho_tau     // Persistencia AR(1) del choque tributario
;

alpha    = 0.33;
beta     = 0.99;
delta    = 0.025;
sigma    = 1.0;
nu       = 1.0;
l_ss     = 1/3;
varphi_h = 0.4;
dy_ss    = 0.40;
gy_ss    = 0.18;
phi_k    = 2.0;
psi_d    = 0.002;
phi_g    = 1.0;
phi_b    = 0.10;
rho_a    = 0.95;
rho_g    = 0.90;
rho_tau  = 0.80;

model;
    # r_star  = 1/beta - 1;
    # rk_ss   = r_star + delta;
    # k_y     = alpha / rk_ss;
    # y_ss    = l_ss * k_y^(alpha / (1 - alpha));
    # k_ss    = k_y * y_ss;
    # i_ss    = delta * k_ss;
    # d_ss    = dy_ss * y_ss;
    # g_ss    = gy_ss * y_ss;
    # c_ss    = y_ss - i_ss - g_ss - r_star * d_ss;
    # w_ss    = (1 - alpha) * y_ss / l_ss;
    # mu      = w_ss * (1 - l_ss)^nu / (c_ss^sigma);
    # tr_h_ss = c_ss - (w_ss * l_ss - g_ss);

    [name='Ecuación de Euler de bonos del hogar ricardiano']
    c_r^(-sigma) = beta * (1 + r) * c_r(+1)^(-sigma);

    [name='Ecuación de Euler del capital (q de Tobin)']
    q * c_r^(-sigma) = beta * c_r(+1)^(-sigma) * (
        rk(+1) + (1 - delta) * q(+1)
        + phi_k * (i(+1) / k - delta) * (i(+1) / k)
        - 0.5 * phi_k * (i(+1) / k - delta)^2
    );

    [name='Q marginal de Tobin']
    q = 1 + phi_k * (i / k(-1) - delta);

    [name='Oferta laboral individual del hogar ricardiano (KPR)']
    mu * (1 - l_r)^(-nu) * c_r^sigma = w;

    [name='Oferta laboral individual del hogar hand-to-mouth (KPR)']
    mu * (1 - l_h)^(-nu) * c_h^sigma = w;

    [name='Restricción presupuestaria del hogar hand-to-mouth']
    c_h = w * l_h - tax + tr_h_ss;

    [name='Consumo agregado']
    c = (1 - varphi_h) * c_r + varphi_h * c_h;

    [name='Trabajo agregado']
    l = (1 - varphi_h) * l_r + varphi_h * l_h;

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

    [name='Balanza comercial']
    tb = y - c - i - g - 0.5 * phi_k * (i / k(-1) - delta)^2 * k(-1);

    [name='Evolución de la deuda externa neta']
    d = (1 + r(-1)) * d(-1) - tb;

    [name='Razón balanza comercial a PIB']
    tby = tb / y;

    [name='Cuenta corriente']
    ca = d(-1) - d;

    [name='Restricción presupuestaria intertemporal del gobierno']
    bg = (1 + r(-1)) * bg(-1) + g - tax;

    [name='Regla fiscal con estabilización de deuda y recorte tributario']
    tax - g_ss = phi_g * (g - g_ss) + phi_b * bg(-1) - y_ss * u_tau;

    [name='Proceso AR(1) del gasto público (pct del PIB)']
    g = (1 - rho_g) * g_ss + rho_g * g(-1) + y_ss * e_g;

    [name='Proceso AR(1) del choque tributario (pct del PIB)']
    u_tau = rho_tau * u_tau(-1) + e_tau;

    [name='Proceso AR(1) de la TFP']
    a = rho_a * a(-1) + e_a;
end;

steady_state_model;
    r     = 1/beta - 1;
    rk    = r + delta;
    k_y_val   = alpha / rk;
    y     = l_ss * k_y_val^(alpha / (1 - alpha));
    k     = k_y_val * y;
    i     = delta * k;
    d     = dy_ss * y;
    g     = gy_ss * y;
    tax   = g;
    bg    = 0.0;
    tb    = r * d;
    c     = y - i - g - tb;
    c_r   = c;
    c_h   = c;
    l     = l_ss;
    l_r   = l_ss;
    l_h   = l_ss;
    w     = (1 - alpha) * y / l;
    q     = 1.0;
    tby   = tb / y;
    ca    = 0.0;
    u_tau = 0.0;
    a     = 0.0;
end;

shocks;
    var e_a;   stderr 0.007;
    var e_g;   stderr 0.01;
    var e_tau; stderr 0.01;
end;

steady;
check;
stoch_simul(order=1, irf=40, hp_filter=1600);
