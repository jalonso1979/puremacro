// ==============================================================================
// a4_rbc_cia.mod
// ==============================================================================
// Macroeconomía Avanzada (MAV) - ITAM, Otoño 2026
// Mazo A4: Extensión Monetaria II — Restricción de Efectivo por Adelantado
// (Cash-in-Advance, Cooley y Hansen 1989; Lucas y Stokey 1987)
//
// Descripción:
//   RBC con precios flexibles donde el consumo c_t requiere efectivo previo
//   (P_t (c_t + cash_i*i_t) <= M_t; M_t se elige al abrir el periodo). El ingreso
//   salarial y de capital se cobra al cierre de t y se valora con lam1_t =
//   beta * E_t[ c(+1)^(-sigma) / pi(+1) ]:
//     - Cuña del impuesto inflacionario en el trabajo:
//         mu * (1 - l_t)^(-nu) = lam1_t * w_t  (igual a w_t * u_c,t / (1 + i_nom,t) sin impuestos)
//     - Rompe la superneutralidad incluso con preferencias separables.
//
// Extensión multichoque: q es log eficiencia de inversión, tau la tasa en
// niveles, g un gasto en bienes, zeta el peso intertemporal y theta el del ocio.
// Con gshare=taubar=0 y sólo e_m se recupera el caso monetario de referencia.
var y c i k l w rk m pi i_nom lam1 lam2 Gamma a q tau ghat g zeta theta d;
varexo e_a e_m e_q e_tau e_g e_zeta e_theta;

parameters alpha beta delta sigma nu l_ss Gamma_ss rho_a rho_m rho_q rho_f rho_pref taubar gshare psi cash_i;

alpha    = 0.33;
beta     = 0.99;
delta    = 0.025;
sigma    = 2.0;      // Misma curvatura CRRA que el caso separable de a4_rbc_miu.mod
nu       = 1.5;
l_ss     = 1/3;
Gamma_ss = 1.01;     // Implica i_nom > 0 en e.e., de modo que la CIA es vinculante
rho_a    = 0.95;
rho_m    = 0.80;

rho_q = 0.90;
rho_f = 0.90;
rho_pref = 0.80;
taubar = 0.0;
gshare = 0.0;
psi = 0.0;
cash_i = 0;  // 1 si la compra de inversión también requiere efectivo de apertura.

model;
    # rk_ss_   = (1+cash_i*(Gamma_ss/beta-1))*(1/beta - 1 + delta)/(1-taubar);
    # ky_ss_   = alpha / rk_ss_;
    # y_ss_    = l_ss * ky_ss_^(alpha / (1 - alpha));
    # k_ss_    = ky_ss_ * y_ss_;
    # i_ss_    = delta * k_ss_;
    # c_ss_    = (1-gshare)*y_ss_ - i_ss_;
    # d_ss_ = c_ss_ + psi*gshare*y_ss_;
    # w_ss_    = (1 - alpha) * y_ss_ / l_ss;
    # lam1_ss_ = beta * d_ss_^(-sigma) / Gamma_ss;
    # mu       = lam1_ss_ * (1-taubar)*w_ss_ * (1 - l_ss)^nu;

    [name='Utilidad marginal del consumo = lam1 + lam2']
    exp(zeta)*d^(-sigma) = lam1 + lam2;

    [name='Oferta intratemporal de trabajo con cuña inflacionaria']
    mu * exp(zeta+theta) * (1-l)^(-nu) = lam1*(1-tau)*w;

    [name='Valor sombra de la riqueza monetaria de cierre de periodo']
    lam1 = beta * exp(zeta(+1))*d(+1)^(-sigma) / pi(+1);

    [name='Ecuación de Euler real del capital']
    (lam1+cash_i*lam2)/exp(q) = beta*(lam1(+1)*(1-tau(+1))*rk(+1)+(1-delta)*(lam1(+1)+cash_i*lam2(+1))/exp(q(+1)));

    [name='Ecuación de Fisher (bono nominal)']
    lam1 * (1 + i_nom) = exp(zeta)*d^(-sigma);

    [name='Restricción de efectivo por adelantado (vinculante)']
    c + cash_i*i = m;

    [name='Identidad de acumulación monetaria real']
    m * pi = Gamma * m(-1);

    [name='Función de producción agregada']
    y = exp(a) * k(-1)^alpha * l^(1 - alpha);

    [name='Producto marginal del capital']
    rk = alpha * y / k(-1);

    [name='Salario real competitivo']
    w = (1 - alpha) * y / l;

    [name='Acumulación del capital']
    k = (1-delta)*k(-1) + exp(q)*i;

    [name='Restricción de recursos']
    y = c + i + g;

    [name='Consumo privado y servicios públicos']
    d = c+psi*g;
    q = rho_q*q(-1)+e_q;
    tau = (1-rho_f)*taubar+rho_f*tau(-1)+e_tau;
    ghat = rho_f*ghat(-1)+e_g;
    g = gshare*y_ss_*exp(ghat);
    zeta = rho_pref*zeta(-1)+e_zeta;
    theta = rho_pref*theta(-1)+e_theta;
    [name='Proceso AR(1) de la productividad neutral']
    a = rho_a * a(-1) + e_a;

    [name='Proceso AR(1) del crecimiento monetario nominal']
    log(Gamma / Gamma_ss) = rho_m * log(Gamma(-1) / Gamma_ss) + e_m;
end;

steady_state_model;
    rk    = (1+cash_i*(Gamma_ss/beta-1))*(1/beta - 1 + delta)/(1-taubar);
    ky_ss = alpha / rk;
    y     = l_ss * ky_ss^(alpha / (1 - alpha));
    k     = ky_ss * y;
    i     = delta * k;
    c     = (1-gshare)*y - i;
    g = gshare*y;
    d = c+psi*g;
    w     = (1 - alpha) * y / l_ss;
    l     = l_ss;
    m     = c + cash_i*i;
    pi    = Gamma_ss;
    i_nom = Gamma_ss / beta - 1;
    lam1  = beta * d^(-sigma) / Gamma_ss;
    lam2  = d^(-sigma) - lam1;
    Gamma = Gamma_ss;
    a = 0; q = 0; tau = taubar; ghat = 0; zeta = 0; theta = 0;
end;

shocks;
    var e_a; stderr 0.007;
    var e_m; stderr 0.005;
    var e_q; stderr 0.007;
    var e_tau; stderr 0.006;
    var e_g; stderr 0.025;
    var e_zeta; stderr 0.01;
    var e_theta; stderr 0.01;
end;

steady;
check;
stoch_simul(order=1, irf=40, hp_filter=1600);
