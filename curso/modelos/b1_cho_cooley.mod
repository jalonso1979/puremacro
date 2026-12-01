// ==============================================================================
// b1_cho_cooley.mod
// ==============================================================================
// Macroeconomía Avanzada (MAV) - ITAM, Otoño 2026
// Mazo B1: Trabajo en los Márgenes Intensivo y Extensivo (Cho & Cooley, 1994)
//
// Descripción:
//   El trabajo agregado se descompone en empleo (margen extensivo, n_t) y horas
//   por trabajador (margen intensivo, h_t), con horas totales l_t = n_t * h_t.
//   La función de producción admite además un efecto semana laboral del capital
//   mediante el parámetro psi (psi = alpha recupera y_t = e^{a_t}(h_t k_{t-1})^alpha (n_t h_t)^{1-alpha}).
//
// Parametrizaciones institucionales B1 (vía load_mod(..., params={...})):
//   - Base EE.UU. (defecto): sigma_e = 0.5, sigma_h = 2.0, psi = 0.0
//   - Semana laboral capital: sigma_e = 0.5, sigma_h = 2.0, psi = 0.33
//   - Europa rígida (EPL):   sigma_e = 4.0, sigma_h = 1.0, psi = 0.0
//
// Correspondencia con la notación del curso:
//   n = empleo (e_t en Cho-Cooley / láminas), h = horas por trabajador,
//   l = horas totales (H_t = n_t * h_t).
//
// Referencia: Cho, J.-O. y Cooley, T. F. (1994), "Employment and Hours Over the
//   Business Cycle", Journal of Economic Dynamics and Control, 18(2), 411-432.
// ==============================================================================

var
    y       // Producto agregado
    c       // Consumo
    k       // Stock de capital al final del período t
    i       // Inversión bruta
    n       // Empleo (margen extensivo)
    h       // Horas por trabajador (margen intensivo)
    l       // Horas totales trabajadas (l = n * h)
    w       // Salario real por hora
    rk      // Tasa de renta del capital
    a       // Productividad total de los factores (log TFP)
;

varexo
    e_a     // Innovación tecnológica
;

parameters
    alpha       // Participación del capital en el ingreso
    beta        // Factor de descuento subjetivo
    delta       // Tasa de depreciación del capital
    n_ss        // Empleo objetivo en estado estacionario
    h_ss        // Horas por trabajador objetivo en estado estacionario
    sigma_e     // Inverso de la elasticidad de Frisch del empleo (margen extensivo)
    sigma_h     // Inverso de la elasticidad de Frisch de horas por trabajador (intensivo)
    psi         // Elasticidad de utilización/semana laboral del capital respecto a h
    rho_a       // Persistencia AR(1) de la TFP
;

alpha   = 0.33;
beta    = 0.99;
delta   = 0.025;
n_ss    = 2/3;
h_ss    = 0.5;
sigma_e = 0.5;
sigma_h = 2.0;
psi     = 0.0;
rho_a   = 0.95;

model;
    // Calibración endógena del estado estacionario y pesos de desutilidad (psi_h, psi_e)
    # l_ss  = n_ss * h_ss;
    # rk_ss = 1/beta - 1 + delta;
    # k_y   = alpha / rk_ss;
    # y_ss  = l_ss * k_y^(alpha / (1 - alpha));
    # k_ss  = k_y * y_ss;
    # i_ss  = delta * k_ss;
    # c_ss  = y_ss - i_ss;
    # w_ss  = (1 - alpha) * y_ss / l_ss;
    # psi_h = ((1 - alpha + psi) / (1 - alpha)) * (w_ss / c_ss);
    # psi_e = (w_ss * h_ss / c_ss - psi_h * h_ss / (1 + sigma_h));

    [name='Ecuación de Euler del consumo']
    1/c = beta / c(+1) * (1 - delta + rk(+1));

    [name='Margen intensivo: oferta óptima de horas por trabajador']
    psi_h * (h / h_ss)^sigma_h = ((1 - alpha + psi) / (1 - alpha)) * w / c;

    [name='Margen extensivo: participación óptima en el empleo']
    psi_e * (n / n_ss)^sigma_e + psi_h * h_ss * ((h / h_ss)^(1 + sigma_h)) / (1 + sigma_h) = w * h / c;

    [name='Horas totales trabajadas']
    l = n * h;

    [name='Función de producción Cobb-Douglas con semana laboral del capital']
    y = exp(a) * k(-1)^alpha * n^(1 - alpha) * (h / h_ss)^psi * h^(1 - alpha);

    [name='Producto marginal del capital']
    rk = alpha * y / k(-1);

    [name='Salario real competitivo por hora']
    w = (1 - alpha) * y / l;

    [name='Ley de movimiento del capital']
    i = k - (1 - delta) * k(-1);

    [name='Restricción agregada de recursos']
    c + i = y;

    [name='Proceso AR(1) de la TFP']
    a = rho_a * a(-1) + e_a;
end;

steady_state_model;
    n  = n_ss;
    h  = h_ss;
    l  = n * h;
    rk = 1/beta - 1 + delta;
    k_y_val = alpha / rk;
    y  = l * k_y_val^(alpha / (1 - alpha));
    k  = k_y_val * y;
    i  = delta * k;
    c  = y - i;
    w  = (1 - alpha) * y / l;
    a  = 0;
end;

shocks;
    var e_a; stderr 0.007;
end;

stoch_simul(order=1, irf=40, hp_filter=1600);
