// ==============================================================================
// b1_soe_completo.mod
// ==============================================================================
// Macroeconomía Avanzada (MAV) - ITAM, Otoño 2026
// Mazo B1: Economía Pequeña y Abierta Completa (Gobierno Realista, Spreads
// Calibrados y Capital de Trabajo)
//
// Descripción:
//   SOE-RBC con hogar representativo GHH, costos de ajuste de capital (phi_k),
//   capital de trabajo (zeta * w * l prefinanciada a la tasa país r_t),
//   bloque fiscal realista (gasto público g_t, impuestos distorsionantes al
//   trabajo tau_l y al consumo tau_c, déficit primario def_p, déficit total
//   def_f y regla de estabilización de deuda pública bg_t), cierre EDEIR y
//   prima soberana p_t calibrada a México (diferencial real trimestral 1997-2019:
//   rho_p = 0.715, sigma_p = 0.00434) más canal endógeno -eta_a * a_t.
// ==============================================================================

var
    y       // Producto agregado
    c       // Consumo privado
    k       // Stock de capital al final del período t
    i       // Inversión bruta
    l       // Horas trabajadas
    w       // Salario real neto pagado al trabajador
    rk      // Producto marginal del capital
    q       // Q marginal de Tobin
    r       // Tasa de interés real país (r* + prima deuda + spread - eta_a*a)
    d       // Deuda externa neta al final del período t
    tb      // Balanza comercial (y - c - i - g - ajuste)
    tby     // Razón balanza comercial a PIB (tb / y)
    ca      // Cuenta corriente (d_{t-1} - d_t)
    g       // Gasto público
    tax_rev // Recaudación tributaria total
    tau_l   // Tasa impositiva efectiva sobre ingreso laboral
    bg      // Deuda pública neta al final del período t
    def_p   // Déficit fiscal primario (g - tax_rev)
    def_f   // Déficit fiscal total (bg - bg(-1))
    u_tau   // Impulso transitorio de recorte de tasa impositiva laboral
    p       // Componente exógeno de spread soberano
    lam     // Utilidad marginal del consumo GHH
    a       // Productividad total de los factores (log TFP)
;

varexo
    e_a     // Innovación tecnológica (TFP)
    e_g     // Innovación de gasto público (en % del PIB estacionario)
    e_tau   // Innovación de recorte impositivo en tau_l (en pp de tasa)
    e_p     // Innovación al spread soberano calibrado
;

parameters
    alpha     // Participación del capital
    beta      // Factor de descuento subjetivo
    delta     // Depreciación trimestral
    sigma     // Aversión al riesgo CRRA sobre la cesta GHH
    omega_ell // Curvatura laboral GHH
    l_ss      // Horas objetivo en estado estacionario
    dy_ss     // Deuda externa neta / PIB trimestral en EE
    bgy_ss    // Deuda pública / PIB trimestral en EE (1.60 = 40% PIB anual)
    gy_ss     // Gasto público / PIB en EE (0.135 = promedio México 2008-2019)
    tau_c     // Tasa fija de impuesto al consumo (IVA efectivo)
    tau_l_ss  // Tasa media de impuesto sobre ingreso laboral
    zeta      // Fracción de nómina prefinanciada (capital de trabajo)
    phi_k     // Costo cuadrático de ajuste del capital
    psi_d     // Pendiente EDEIR respecto a la deuda externa
    eta_a     // Sensibilidad contracíclica del spread a la PTF
    phi_b     // Respuesta fiscal de tau_l para estabilizar la deuda pública
    rho_a     // Persistencia AR(1) de la PTF
    rho_g     // Persistencia AR(1) del gasto público
    rho_tau   // Persistencia AR(1) del impulso tributario
    rho_p     // Persistencia AR(1) del spread país (calibrada a México)
;

alpha     = 0.33;
beta      = 0.99;
delta     = 0.025;
sigma     = 2.0;
omega_ell = 1.6;
l_ss      = 1/3;
dy_ss     = 0.40;
bgy_ss    = 1.60;
gy_ss     = 0.135;
tau_c     = 0.10;
tau_l_ss  = 0.16;
zeta      = 1.0;
phi_k     = 15.0;
psi_d     = 0.02;
eta_a     = 0.25;
phi_b     = 0.15;
rho_a     = 0.95;
rho_g     = 0.939;
rho_tau   = 0.80;
rho_p     = 0.715;

model;
    # r_star  = 1/beta - 1;
    # rk_ss   = r_star + delta;
    # k_y     = alpha / rk_ss;
    # y_ss    = l_ss * k_y^(alpha / (1 - alpha));
    # k_ss    = k_y * y_ss;
    # i_ss    = delta * k_ss;
    # d_ss    = dy_ss * y_ss;
    # bg_ss   = bgy_ss * y_ss;
    # g_ss    = gy_ss * y_ss;
    # c_ss    = y_ss - i_ss - g_ss - r_star * d_ss;
    # w_ss    = (1 - alpha) * y_ss / (l_ss * (1 + zeta * r_star));
    # psi_ell = ((1 - tau_l_ss) / (1 + tau_c)) * w_ss / (l_ss^(omega_ell - 1));
    # t0_ss   = g_ss + r_star * bg_ss - (tau_c * c_ss + tau_l_ss * w_ss * l_ss);

    [name='Utilidad marginal del consumo (GHH)']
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

    [name='Oferta intratemporal de trabajo GHH con cuña tributaria']
    psi_ell * l^(omega_ell - 1) = ((1 - tau_l) / (1 + tau_c)) * w;

    [name='Demanda de trabajo con capital de trabajo']
    w * (1 + zeta * r) = (1 - alpha) * y / l;

    [name='Función de producción Cobb-Douglas']
    y = exp(a) * k(-1)^alpha * l^(1 - alpha);

    [name='Producto marginal del capital']
    rk = alpha * y / k(-1);

    [name='Ley de movimiento del capital']
    i = k - (1 - delta) * k(-1);

    [name='Tasa de interés país con cierre EDEIR, spread calibrado y canal TFP']
    r = r_star + psi_d * (exp(d - d_ss) - 1) + p - eta_a * a;

    [name='Balanza comercial']
    tb = y - c - i - g - 0.5 * phi_k * (i / k(-1) - delta)^2 * k(-1);

    [name='Evolución de la deuda externa neta']
    d = (1 + r(-1)) * d(-1) - tb;

    [name='Razón balanza comercial a PIB']
    tby = tb / y;

    [name='Cuenta corriente']
    ca = d(-1) - d;

    [name='Recaudación tributaria']
    tax_rev = tau_c * c + tau_l * w * l + t0_ss;

    [name='Evolución de la deuda pública neta']
    bg = (1 + r(-1)) * bg(-1) + g - tax_rev;

    [name='Déficit fiscal primario']
    def_p = g - tax_rev;

    [name='Déficit fiscal total']
    def_f = bg - bg(-1);

    [name='Regla fiscal distorsionante sobre tau_l']
    tau_l - tau_l_ss = phi_b * (bg(-1) - bg_ss) / y_ss - u_tau;

    [name='Proceso AR(1) del gasto público']
    g = (1 - rho_g) * g_ss + rho_g * g(-1) + y_ss * e_g;

    [name='Proceso AR(1) del recorte tributario']
    u_tau = rho_tau * u_tau(-1) + e_tau;

    [name='Proceso AR(1) del spread soberano calibrado']
    p = rho_p * p(-1) + e_p;

    [name='Proceso AR(1) de la PTF']
    a = rho_a * a(-1) + e_a;
end;

steady_state_model;
    r       = 1/beta - 1;
    rk      = r + delta;
    k_y_val = alpha / rk;
    y       = l_ss * k_y_val^(alpha / (1 - alpha));
    k       = k_y_val * y;
    i       = delta * k;
    d       = dy_ss * y;
    bg      = bgy_ss * y;
    g       = gy_ss * y;
    tb      = r * d;
    c       = y - i - g - tb;
    l       = l_ss;
    w       = (1 - alpha) * y / (l * (1 + zeta * r));
    q       = 1.0;
    tby     = tb / y;
    ca      = 0.0;
    tau_l   = tau_l_ss;
    tax_rev = g + r * bg;
    def_p   = g - tax_rev;
    def_f   = 0.0;
    u_tau   = 0.0;
    p       = 0.0;
    a       = 0.0;
    psi_val = ((1 - tau_l) / (1 + tau_c)) * w / (l^(omega_ell - 1));
    lam     = (c - psi_val * l^omega_ell / omega_ell)^(-sigma);
end;

shocks;
    var e_a;   stderr 0.0068;
    var e_g;   stderr 0.0012;
    var e_tau; stderr 0.0050;
    var e_p;   stderr 0.00434;
end;

steady;
check;
stoch_simul(order=1, irf=40, hp_filter=1600);
