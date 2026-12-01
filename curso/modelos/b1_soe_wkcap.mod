// ==============================================================================
// b1_soe_wkcap.mod
// ==============================================================================
// Macroeconomía Avanzada (MAV) - ITAM, Otoño 2026
// Mazo B1: Capital de Trabajo y Margen Financiero País (Neumeyer & Perri, 2005)
//
// Descripción:
//   SOE-RBC con preferencias GHH (omega_ell = 1.6), costos de ajuste de capital
//   (phi_k = 3.0), cierre EDEIR (psi_d = 0.002), choque de spread soberano (p_t)
//   con componente endógeno opcional (-eta_a * a_t), y fricción de capital de
//   trabajo (fracción zeta de la nómina financiada a la tasa r_t):
//       w_t * (1 + zeta * r_t) = (1 - alpha) * y_t / l_t.
//   En esta aplicación, el interés de la nómina es un ingreso del intermediario
//   doméstico que vuelve al hogar. No se deduce un pago adicional al exterior.
//   La tasa intratrimestral r_t se observa antes de contratar horas. En el
//   calendario de Neumeyer y Perri, el contrato usa la tasa anterior.
//
// Cuña de estado estacionario (con fix_psi = 1.0 fijando psi_{ell,0} de zeta=0):
//   - zeta = 0.0 => w_ss = 2.0203, l_ss = 0.3333
//   - zeta = 1.0 => w_ss = 2.0001, l_ss = 0.3278
//   (Si se pasa fix_psi = 0.0 se recalibra psi_ell para mantener l_ss = 1/3.)
//
// Experimentos clave B1 (vía load_mod / sigma={...}):
//   - sigma_p = 0.0025 (defecto): FEVD_ep(y h1=2.1%, h16=10.1%), corr(l,y/l)=+0.899
//   - sigma_p = 0.0070:           FEVD_ep(y h1=14.2%, h16=46.9%), corr(l,y/l)=+0.603
//
// Referencia: Neumeyer, P. A. y Perri, F. (2005), "Business Cycles in Emerging
//   Economies: The Role of Interest Rates", JME, 52(2), 345-380.
// ==============================================================================

var
    y       // Producto agregado
    c       // Consumo
    k       // Stock de capital al final del período t
    i       // Inversión bruta
    l       // Horas trabajadas
    w       // Salario real neto pagado al trabajador
    rk      // Producto marginal del capital
    q       // Q marginal de Tobin
    r       // Tasa de interés real país (incluye prima soberana)
    d       // Deuda externa neta al final del período t
    tb      // Balanza comercial
    tby     // Razón balanza comercial a PIB (tb / y)
    ca      // Cuenta corriente (d_{t-1} - d_t)
    lam     // Utilidad marginal del consumo (GHH)
    p       // Componente exógeno de spread soberano
    a       // Productividad total de los factores (log TFP)
;

varexo
    e_a     // Innovación tecnológica (TFP)
    e_p     // Innovación al spread soberano país
;

parameters
    alpha       // Participación del capital en el ingreso
    beta        // Factor de descuento subjetivo
    delta       // Tasa de depreciación del capital
    sigma       // Aversión al riesgo CRRA sobre la cesta GHH
    omega_ell   // Curvatura GHH de horas (1.6 => Frisch = 1/0.6 = 1.667)
    l_ss        // Horas objetivo de referencia (en zeta = 0)
    dy_ss       // Razón deuda externa a PIB trimestral objetivo
    zeta        // Fracción de la nómina financiada con capital de trabajo [0, 1]
    phi_k       // Costo cuadrático de ajuste del capital
    psi_d       // Elasticidad de la prima de riesgo respecto a la deuda externa
    eta_a       // Sensibilidad contracíclica endógena del spread a TFP
    rho_a       // Persistencia AR(1) de la TFP
    rho_p       // Persistencia AR(1) del spread país
    fix_psi     // 1 = mantener psi_{ell,0} fijo (muestra cuña SS); 0 = recalibrar l=l_ss
;

alpha     = 0.33;
beta      = 0.99;
delta     = 0.025;
sigma     = 2.0;
omega_ell = 1.6;
l_ss      = 1/3;
dy_ss     = 0.40;
zeta      = 1.0;
phi_k     = 3.0;
psi_d     = 0.002;
eta_a     = 0.0;
rho_a     = 0.95;
rho_p     = 0.80;
fix_psi   = 1.0;

model;
    # r_star    = 1/beta - 1;
    # rk_ss     = r_star + delta;
    # k_y       = alpha / rk_ss;
    # y_ss_0    = l_ss * k_y^(alpha / (1 - alpha));
    # w_ss_0    = (1 - alpha) * y_ss_0 / l_ss;
    # psi_ell_0 = w_ss_0 / (l_ss^(omega_ell - 1));
    # w_ss_fix  = w_ss_0 / (1 + zeta * r_star);
    # l_ss_act  = (1 - fix_psi) * l_ss + fix_psi * (w_ss_fix / psi_ell_0)^(1 / (omega_ell - 1));
    # y_ss      = l_ss_act * k_y^(alpha / (1 - alpha));
    # d_ss      = dy_ss * y_ss;
    # psi_ell   = (1 - fix_psi) * (w_ss_fix / (l_ss^(omega_ell - 1))) + fix_psi * psi_ell_0;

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

    [name='Oferta intratemporal de trabajo GHH']
    psi_ell * l^(omega_ell - 1) = w;

    [name='Demanda de trabajo con cuña financiera de capital de trabajo']
    w * (1 + zeta * r) = (1 - alpha) * y / l;

    [name='Función de producción Cobb-Douglas']
    y = exp(a) * k(-1)^alpha * l^(1 - alpha);

    [name='Producto marginal del capital']
    rk = alpha * y / k(-1);

    [name='Ley de movimiento del capital']
    i = k - (1 - delta) * k(-1);

    [name='Tasa de interés país con cierre EDEIR, spread exógeno y canal TFP']
    r = r_star + psi_d * (exp(d - d_ss) - 1) + p - eta_a * a;

    [name='Balanza comercial']
    tb = y - c - i - 0.5 * phi_k * (i / k(-1) - delta)^2 * k(-1);

    [name='Evolución de la deuda externa neta']
    d = (1 + r(-1)) * d(-1) - tb;

    [name='Razón balanza comercial a PIB']
    tby = tb / y;

    [name='Cuenta corriente']
    ca = d(-1) - d;

    [name='Proceso AR(1) del spread soberano']
    p = rho_p * p(-1) + e_p;

    [name='Proceso AR(1) de la TFP']
    a = rho_a * a(-1) + e_a;
end;

steady_state_model;
    r       = 1/beta - 1;
    rk      = r + delta;
    k_y_val     = alpha / rk;
    y_0     = l_ss * k_y_val^(alpha / (1 - alpha));
    w_0     = (1 - alpha) * y_0 / l_ss;
    psi_0   = w_0 / (l_ss^(omega_ell - 1));
    w_fix   = w_0 / (1 + zeta * r);
    l       = (1 - fix_psi) * l_ss + fix_psi * (w_fix / psi_0)^(1 / (omega_ell - 1));
    y       = l * k_y_val^(alpha / (1 - alpha));
    k       = k_y_val * y;
    i       = delta * k;
    d       = dy_ss * y;
    w       = (1 - alpha) * y / (l * (1 + zeta * r));
    tb      = r * d;
    c       = y - i - tb;
    q       = 1.0;
    tby     = tb / y;
    ca      = 0.0;
    psi_act = (1 - fix_psi) * (w / (l^(omega_ell - 1))) + fix_psi * psi_0;
    lam     = (c - psi_act * l^omega_ell / omega_ell)^(-sigma);
    p       = 0.0;
    a       = 0.0;
end;

shocks;
    var e_a; stderr 0.007;
    var e_p; stderr 0.0025;
end;

steady;
check;
stoch_simul(order=1, irf=40, hp_filter=1600);
