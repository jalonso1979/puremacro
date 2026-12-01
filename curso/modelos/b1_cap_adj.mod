// ==============================================================================
// b1_cap_adj.mod
// ==============================================================================
// Macroeconomía Avanzada (MAV) - ITAM, Otoño 2026
// Mazo B1: Costos de Ajuste del Capital, Choque IST e Irreversibilidad (OccBin)
//
// Descripción:
//   RBC con costos cuadráticos de ajuste en el stock de capital:
//       Phi_k = (phi_k / 2) * (i_t / k_{t-1} - delta)^2 * k_{t-1},
//   tecnología específica a la inversión (IST, z_i) que reduce el precio
//   relativo de la inversión p_I = e^{-z_i}, precio sombra instalado (q) y multiplicador
//   de irreversibilidad (xi >= 0 cuando i_t = 0). La q marginal de Tobin,
//   en unidades de costo de reposición, se obtiene dividiendo q por p_I.
//   uso_variable=1 permite elegir u. El desgaste se valora al precio q
//   del capital instalado. Con uso_variable=0 se recupera el ejercicio u=1.
//
// Uso en Python (puremacro >= 5.9):
//   1. Modelo sin restricción / IST / costos de ajuste:
//      m = load_mod("modelos/b1_cap_adj.mod", params={"phi_k": 2.0})  # o phi_k=10.0
//      m.irf("e_a", 40, size=0.007)
//      m.irf("e_i", 40, size=0.007)  # choque IST (stderr=1e-6 por defecto)
//   2. Calibración de EUA con uso elegido y prueba de irreversibilidad del Mazo 7:
//      from scripts.momentos_capital_b1 import calibracion_conjunta, irreversibilidad_conjunta
//      elegido, fijo, momentos, parametros = calibracion_conjunta()
//      umbral, casos = irreversibilidad_conjunta(elegido, parametros)
//      # Cada caso devuelve la innovación en log PTF, la solución OccBin y
//      # el número de trimestres con multiplicador positivo.
//
// Referencias: Hayashi (1982); Greenwood, Hercowitz y Krusell (1997);
//   Guerrieri y Iacoviello (2015, OccBin).
// ==============================================================================

var
    y       // Producto agregado
    c       // Consumo
    k       // Stock de capital al final del período t
    i       // Inversión bruta en bienes de capital
    l       // Horas trabajadas
    w       // Salario real
    rk      // Renta de una unidad de servicios de capital
    u       // Utilización del capital instalado
    deltau  // Depreciación del trimestre
    q       // Precio sombra del capital instalado en unidades de c; q marginal de Tobin = q / exp(-z_i)
    z_i     // Tecnología específica a la inversión (log IST)
    a       // Productividad total de los factores (log TFP)
    xi      // Multiplicador de Kuhn-Tucker de irreversibilidad (i_t >= 0)
;

varexo
    e_a     // Innovación tecnológica neutral (TFP)
    e_i     // Innovación tecnológica específica a la inversión (IST)
;

parameters
    alpha       // Participación del capital en el ingreso
    beta        // Factor de descuento subjetivo
    delta       // Tasa de depreciación del capital
    nu          // Curvatura de desutilidad del ocio KPR
    l_ss        // Horas objetivo en estado estacionario
    phi_k       // Parámetro de costo cuadrático de ajuste del capital
    uso_variable // 0: uso fijo, 1: elección interior
    psi_u       // Elasticidad del desgaste marginal respecto al uso
    rho_a       // Persistencia AR(1) de la TFP
    rho_i       // Persistencia AR(1) del choque IST
    bind_irr    // Selector de régimen OccBin: 0 = libre (xi=0), 1 = restringido (i=0)
;

alpha    = 0.33;
beta     = 0.99;
delta    = 0.025;
nu       = 1.0;
l_ss     = 1/3;
phi_k    = 2.0;
uso_variable = 0.0;
psi_u    = 1.0;
rho_a    = 0.95;
rho_i    = 0.90;
bind_irr = 0.0;

model;
    # rk_ss = 1/beta - 1 + delta;
    # k_y   = alpha / rk_ss;
    # y_ss  = l_ss * k_y^(alpha / (1 - alpha));
    # k_ss  = k_y * y_ss;
    # i_ss  = delta * k_ss;
    # c_ss  = y_ss - i_ss;
    # w_ss  = (1 - alpha) * y_ss / l_ss;
    # mu    = w_ss * (1 - l_ss)^nu / c_ss;

    [name='Ecuación de Euler del capital (q de Tobin)']
    q / c = beta / c(+1) * (
        u(+1) * rk(+1) + (1 - deltau(+1)) * q(+1)
        + phi_k * (i(+1) / k - delta) * (i(+1) / k)
        - 0.5 * phi_k * (i(+1) / k - delta)^2
    );

    [name='Q marginal de Tobin con IST e irreversibilidad']
    q = exp(-z_i) + phi_k * (i / k(-1) - delta) - xi;

    [name='Oferta intratemporal de trabajo']
    mu * (1 - l)^(-nu) * c = w;

    [name='Función de producción Cobb-Douglas']
    y = exp(a) * (u * k(-1))^alpha * l^(1 - alpha);

    [name='Producto marginal del capital']
    rk = alpha * y / (u * k(-1));

    [name='Utilización elegida o fijada en uno']
    (1 - uso_variable) * (u - 1) + uso_variable * (q * rk_ss * u^psi_u - rk) = 0;

    [name='Depreciación por intensidad de uso']
    deltau = delta + rk_ss * (u^(1 + psi_u) - 1) / (1 + psi_u);

    [name='Salario real competitivo']
    w = (1 - alpha) * y / l;

    [name='Ley de movimiento del capital']
    i = k - (1 - deltau) * k(-1);

    [name='Restricción de recursos con precio relativo IST y costo de ajuste']
    c + exp(-z_i) * i + 0.5 * phi_k * (i / k(-1) - delta)^2 * k(-1) = y;

    [name='Proceso AR(1) de la TFP']
    a = rho_a * a(-1) + e_a;

    [name='Proceso AR(1) de la IST']
    z_i = rho_i * z_i(-1) + e_i;

    [name='Régimen de irreversibilidad OccBin (0: xi=0; 1: i=0)']
    (1 - bind_irr) * xi + bind_irr * i = 0;
end;

steady_state_model;
    rk  = 1/beta - 1 + delta;
    u   = 1.0;
    deltau = delta;
    k_y_val = alpha / rk;
    y   = l_ss * k_y_val^(alpha / (1 - alpha));
    k   = k_y_val * y;
    i   = delta * k;
    c   = y - i;
    l   = l_ss;
    w   = (1 - alpha) * y / l;
    q   = 1.0;
    z_i = 0.0;
    a   = 0.0;
    xi  = 0.0;
end;

shocks;
    var e_a; stderr 0.007;
    // Mínimo positivo (1e-6) para factorización Cholesky en simulate() preservando momentos TFP puros;
    // pase size=0.007 en irf("e_i", ...) o sigma={"e_a": 0.007, "e_i": 0.007} para choques IST.
    var e_i; stderr 1e-6;
end;

stoch_simul(order=1, irf=40, hp_filter=1600);
