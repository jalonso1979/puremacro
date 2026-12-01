// RBC trimestral. y, q y a son desviaciones logarítmicas sin multiplicar por 100.
// Crear la muestra con python -m scripts.evidencia_rbc_a4 desde la raíz.
// En esta carpeta: dynare a4_estimacion_tecnologias.mod
var k a q c l y inv;
varexo e_a e_q;
parameters alpha beta delta nu lbar rho_a rho_q;
alpha = 0.33;
beta = 0.99;
delta = 0.025;
nu = 1;
lbar = 1/3;
rho_a = 0.9;
rho_q = 0.9;

model(linear);
    # rk = 1/beta - 1 + delta;
    # si = delta*alpha/rk;
    a = rho_a*a(-1) + e_a;
    q = rho_q*q(-1) + e_q;
    y = a + alpha*k(-1) + (1-alpha)*l;
    y = (1-si)*c + si*inv;
    k = (1-delta)*k(-1) + delta*(inv+q);
    c + nu*lbar/(1-lbar)*l = y-l;
    c(+1)-c = beta*rk*(y(+1)-k) + q-beta*(1-delta)*q(+1);
end;
shocks;
    var e_a; stderr 0.007;
    var e_q; stderr 0.007;
end;
steady;
check;
// Añadir -DPTF_OBSERVADA=1 para usar directamente la PTF de Fernald.
@#ifdef PTF_OBSERVADA
    varobs a q;
@#else
    varobs y q;
@#endif
estimated_params;
    rho_a, beta_pdf, 0.85, 0.08;
    rho_q, beta_pdf, 0.85, 0.08;
    stderr e_a, inv_gamma_pdf, 0.008, 0.004;
    stderr e_q, inv_gamma_pdf, 0.008, 0.004;
end;
set_dynare_seed(417);
estimation(datafile='../notebooks/data_curso/a4_tecnologias_obs.csv',
           mode_compute=4, mh_replic=18000, mh_nblocks=2, mh_drop=0.5,
           mh_jscale=0.85, nodisplay, nograph, nodiagnostic);
