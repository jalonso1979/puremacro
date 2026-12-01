// ==============================================================================
// a4_home_prod_ces.mod
// ==============================================================================
// Macroeconomía Avanzada (MAV) - ITAM, Otoño 2026
// Mazo A4 (Apéndice): Producción Doméstica CES (Benhabib, Rogerson & Wright, 1991)
//
// Descripción:
//   RBC multisectorial con consumo compuesto CES de bienes de mercado (cm) y
//   producción doméstica (ch), donde ch combina bienes durables (kd) y horas
//   domésticas (m) bajo tecnología CES sujeta a choques correlacionados (e_m, e_h):
//       c_t  = [ chi * cm_t^varsigma_c + (1 - chi) * ch_t^varsigma_c ]^(1 / varsigma_c),
//       ch_t = exp(a_h) * [ eta * kd_{t-1}^varsigma_h + (1 - eta) * m_t^varsigma_h ]^(1 / varsigma_h).
//   Estado estacionario objetivo calibrado:
//       l_m = 0.3300, m = 0.2500, kd / ym = 6.0000, cm / ym = 0.6150, mu = 0.6396.
//
// Calibraciones A4 (vía load_mod(..., params={...})):
//   - Base (defecto):       chi=0.4590, eta=0.2615, varsigma_c=0.60, varsigma_h= 0.05
//   - Alta sustituibilidad: chi=0.5100, eta=0.4390, varsigma_c=0.75, varsigma_h=-0.20
//
// Referencia: Benhabib, J., Rogerson, R. y Wright, R. (1991), "Homework in
//   Macroeconomics: Household Production and Aggregate Fluctuations", JPE, 99(6).
// ==============================================================================

var
    ym      // Producto de mercado
    cm      // Consumo de bienes de mercado
    ch      // Consumo producido en el hogar
    c       // Consumo compuesto CES
    km      // Capital productivo de mercado al final del período t
    kd      // Stock de bienes durables del hogar al final del período t
    im      // Inversión bruta en capital de mercado
    id      // Inversión bruta en bienes durables del hogar
    itot    // Inversión bruta total (im + id)
    l_m     // Horas trabajadas en el mercado
    m       // Horas dedicadas a la producción doméstica
    w       // Salario real de mercado
    rk      // Producto marginal del capital de mercado
    a_m     // Productividad de mercado (log TFP mercado)
    a_h     // Productividad doméstica (log TFP hogar)
;

varexo
    e_m     // Innovación tecnológica de mercado
    e_h     // Innovación tecnológica doméstica
;

parameters
    alpha       // Participación del capital de mercado en ym
    beta        // Factor de descuento subjetivo
    delta       // Tasa de depreciación común (km y kd)
    nu          // Curvatura de desutilidad del ocio (1 - l_m - m)
    chi         // Peso del consumo de mercado en el agregador CES
    eta         // Peso del stock durable en la producción doméstica CES
    varsigma_c  // Parámetro CES consumo mercado/hogar (elasticidad = 1/(1 - varsigma_c))
    varsigma_h  // Parámetro CES durable/tiempo hogar (elasticidad = 1/(1 - varsigma_h))
    mu          // Peso del ocio en la función de utilidad
    rho_m       // Persistencia AR(1) de la productividad de mercado
    rho_h       // Persistencia AR(1) de la productividad doméstica
;

alpha      = 0.33;
beta       = 0.99;
delta      = 0.025;
nu         = 1.0;
chi        = 0.4590;
eta        = 0.2615;
varsigma_c = 0.60;
varsigma_h = 0.05;
mu         = 0.6396;
rho_m      = 0.95;
rho_h      = 0.95;

model;
    # uc_cm   = (c / cm)^(1 - varsigma_c) * chi / c;
    # uc_ch   = (c / ch)^(1 - varsigma_c) * (1 - chi) / c;
    # uc_cm_p = (c(+1) / cm(+1))^(1 - varsigma_c) * chi / c(+1);
    # uc_ch_p = (c(+1) / ch(+1))^(1 - varsigma_c) * (1 - chi) / c(+1);
    # ch_kd_p = exp(a_h(+1)) * (ch(+1) / (exp(a_h(+1)) * kd))^(1 - varsigma_h) * eta;

    [name='Agregador CES del consumo compuesto']
    c = (chi * cm^varsigma_c + (1 - chi) * ch^varsigma_c)^(1 / varsigma_c);

    [name='Función de producción doméstica CES']
    ch = exp(a_h) * (eta * kd(-1)^varsigma_h + (1 - eta) * m^varsigma_h)^(1 / varsigma_h);

    [name='Ecuación de Euler del capital de mercado']
    uc_cm = beta * uc_cm_p * (1 - delta + rk(+1));

    [name='Ecuación de Euler de bienes durables del hogar']
    uc_cm = beta * (uc_cm_p * (1 - delta) + uc_ch_p * ch_kd_p);

    [name='Oferta intratemporal de trabajo de mercado vs. ocio']
    mu * (1 - l_m - m)^(-nu) = uc_cm * w;

    [name='Asignación óptima de horas entre mercado y hogar']
    uc_cm * w = uc_ch * exp(a_h) * (ch / (exp(a_h) * m))^(1 - varsigma_h) * (1 - eta);

    [name='Función de producción de mercado']
    ym = exp(a_m) * km(-1)^alpha * l_m^(1 - alpha);

    [name='Producto marginal del capital de mercado']
    rk = alpha * ym / km(-1);

    [name='Salario real competitivo']
    w = (1 - alpha) * ym / l_m;

    [name='Acumulación de capital de mercado']
    im = km - (1 - delta) * km(-1);

    [name='Acumulación de durables del hogar']
    id = kd - (1 - delta) * kd(-1);

    [name='Inversión bruta total']
    itot = im + id;

    [name='Restricción de recursos del sector de mercado']
    cm + im + id = ym;

    [name='Proceso AR(1) de la productividad de mercado']
    a_m = rho_m * a_m(-1) + e_m;

    [name='Proceso AR(1) de la productividad doméstica']
    a_h = rho_h * a_h(-1) + e_h;
end;

initval;
    ym   = 0.995;
    km   = 9.355;
    kd   = 5.970;
    im   = 0.234;
    id   = 0.149;
    itot = 0.383;
    cm   = 0.612;
    l_m  = 0.330;
    m    = 0.250;
    w    = 2.020;
    rk   = 0.0351;
    ch   = 0.650;
    c    = 0.630;
    a_m  = 0.0;
    a_h  = 0.0;
end;
steady;

shocks;
    var e_m; stderr 0.007;
    var e_h; stderr 0.007;
    corr e_m, e_h = 0.66;
end;

stoch_simul(order=1, irf=40, hp_filter=1600);
