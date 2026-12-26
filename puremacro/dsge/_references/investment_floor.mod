// j = (I - Ibar)/Kbar. Las variables salvo j, xi y a están en desviaciones log.
var a q k c l y j xi;
varexo e_a e_q;
parameters alpha beta delta nu lbar rho rho_q;
alpha=.33; beta=.99; delta=.025; nu=1.5; lbar=.33; rho=.95; rho_q=.87;
model(linear);
    # rk=1/beta-1+delta;
    # yk=rk/alpha;
    a=rho*a(-1)+e_a;
    q=rho_q*q(-1)+e_q;
    y=a+alpha*k(-1)+(1-alpha)*l;
    c+(1+nu*lbar/(1-lbar))*l=y;
    yk*y=(yk-delta)*c+j;
    k=(1-delta)*k(-1)+j+delta*q;
    c(+1)-c-xi+beta*(1-delta)*xi(+1)=beta*rk*(y(+1)-k)+q-beta*(1-delta)*q(+1);
    [name='piso',relax='INV'] xi=0;
    [name='piso',bind='INV'] j=-delta;
end;
occbin_constraints;
    name 'INV'; bind j < -delta-1e-9; relax xi < -1e-9;
end;
shocks(surprise);
@#ifdef CHOQUE_EQUIPO
    var e_q; periods 1; values (log(0.70));
@#else
    var e_a; periods 1; values (log(0.90));
@#endif
end;
steady;
occbin_setup;
occbin_solver(simul_periods=160);
