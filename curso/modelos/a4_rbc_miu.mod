// ==============================================================================
// a4_rbc_miu.mod
// ==============================================================================
// Macroeconomía Avanzada (MAV) - ITAM, Otoño 2026
// Mazo A4: Extensión Monetaria I — Dinero en la Función de Utilidad (Sidrauski, 1967)
//
// Descripción:
//   RBC descentralizado con dinero real m_t = M_t/P_t dentro de una función
//   CES no necesariamente separable entre consumo c_t y saldos reales m_t:
//       x_t = [ omega_c * c_t^eta_m + (1 - omega_c) * m_t^eta_m ]^(1 / eta_m),
//       U_t = x_t^(1 - sigma) / (1 - sigma) + mu * (1 - l_t)^(1 - nu) / (1 - nu).
//
// Casos clave (vía load_mod(..., params={...})):
//   - Separable exacto (defecto): sigma = 2.0, eta_m = -1.0  =>  1 - sigma - eta_m = 0
//     (U_cm = 0: dicotomía clásica y superneutralidad exacta del dinero).
//   - Complementos (U_cm > 0):    sigma = 1.5, eta_m = -2.0  =>  1 - sigma - eta_m > 0
//     (el alza inflacionaria contrae m_t, reduce U_c y contrae levemente l_t y y_t).
//
// Extensión multichoque: q es log eficiencia de inversión, tau la tasa en
// niveles, g un gasto en bienes, zeta el peso intertemporal y theta el del ocio.
// Con gshare=taubar=0 y sólo e_m se recupera el caso monetario de referencia.
var y c i k l w rk x uc um pi i_nom m Gamma a q tau ghat g zeta theta d;
varexo e_a e_m e_q e_tau e_g e_zeta e_theta;

parameters alpha beta delta sigma eta_m omega_c nu l_ss Gamma_ss rho_a rho_m rho_q rho_f rho_pref taubar gshare psi;

alpha    = 0.33;
beta     = 0.99;
delta    = 0.025;
sigma    = 2.0;      // Con eta_m = -1.0 se cumple sigma = 1 - eta_m => U_cm = 0 (separable)
eta_m    = -1.0;     // Elasticidad de sustitución (c, m) = 1 / (1 - eta_m) = 0.50
omega_c  = 0.996;    // Referencia para eta_m=-1, beta=.99 y Gamma_ss=1.01. En la lámina se recalibra para m/c=.45.
nu       = 1.5;
l_ss     = 1/3;
Gamma_ss = 1.01;     // Crecimiento monetario trimestral (~4% anual de inflación)
rho_a    = 0.95;
rho_m    = 0.80;

rho_q = 0.90;
rho_f = 0.90;
rho_pref = 0.80;
taubar = 0.0;
gshare = 0.0;
psi = 0.0;

model;
    # rk_ss_   = (1/beta - 1 + delta)/(1-taubar);
    # ky_ss_   = alpha / rk_ss_;
    # y_ss_    = l_ss * ky_ss_^(alpha / (1 - alpha));
    # k_ss_    = ky_ss_ * y_ss_;
    # i_ss_    = delta * k_ss_;
    # c_ss_    = (1-gshare)*y_ss_ - i_ss_;
    # d_ss_ = c_ss_ + psi*gshare*y_ss_;
    # w_ss_    = (1 - alpha) * y_ss_ / l_ss;
    # inom_ss_ = Gamma_ss / beta - 1;
    # mc_ss_   = (omega_c / (1 - omega_c) * inom_ss_)^(1 / (eta_m - 1));
    # m_ss_    = mc_ss_ * d_ss_;
    # x_ss_    = (omega_c * d_ss_^eta_m + (1 - omega_c) * m_ss_^eta_m)^(1 / eta_m);
    # uc_ss_   = omega_c * x_ss_^(1 - sigma - eta_m) * d_ss_^(eta_m - 1);
    # mu       = uc_ss_ * (1-taubar)*w_ss_ * (1 - l_ss)^nu;

    [name='Agregador CES consumo-saldos reales']
    x = (omega_c * d^eta_m + (1 - omega_c) * m^eta_m)^(1 / eta_m);

    [name='Utilidad marginal del consumo']
    uc = exp(zeta) * omega_c * x^(1 - sigma - eta_m) * d^(eta_m - 1);

    [name='Utilidad marginal de los saldos reales']
    um = exp(zeta) * (1 - omega_c) * x^(1 - sigma - eta_m) * m^(eta_m - 1);

    [name='Oferta intratemporal de trabajo']
    mu * exp(zeta+theta) * (1-l)^(-nu) = uc*(1-tau)*w;

    [name='Ecuación de Euler real del capital']
    uc/exp(q) = beta*uc(+1)*((1-tau(+1))*rk(+1)+(1-delta)/exp(q(+1)));

    [name='Valor de la renta de cierre, con cartera elegida en la apertura']
    uc = beta * (uc(+1) + um(+1)) / pi(+1);

    [name='Demanda óptima de dinero (MIU)']
    um / uc = i_nom;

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
    rk    = (1/beta - 1 + delta)/(1-taubar);
    ky_ss = alpha / rk;
    y     = l_ss * ky_ss^(alpha / (1 - alpha));
    k     = ky_ss * y;
    i     = delta * k;
    c     = (1-gshare)*y - i;
    g = gshare*y;
    d = c+psi*g;
    w     = (1 - alpha) * y / l_ss;
    l     = l_ss;
    pi    = Gamma_ss;
    i_nom = Gamma_ss / beta - 1;
    mc_ss = (omega_c / (1 - omega_c) * i_nom)^(1 / (eta_m - 1));
    m     = mc_ss * d;
    x     = (omega_c * d^eta_m + (1 - omega_c) * m^eta_m)^(1 / eta_m);
    uc    = omega_c * x^(1 - sigma - eta_m) * d^(eta_m - 1);
    um    = (1 - omega_c) * x^(1 - sigma - eta_m) * m^(eta_m - 1);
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
