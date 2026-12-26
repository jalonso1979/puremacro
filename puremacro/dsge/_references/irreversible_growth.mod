// Fixed labour, log utility and a floor on gross investment.
// Capital is inherited. The multiplier is measured in utility units.
var z k y c inv mu;
varexo eps;
parameters alpha beta delta rho phi;
alpha=.33; beta=.99; delta=.025; rho=.85;
@#ifdef REPLACEMENT
    phi=.80;
@#else
    phi=0;
@#endif
model;
    z=rho*z(-1)+eps;
    y=exp(z)*k(-1)^alpha;
    k=(1-delta)*k(-1)+inv;
    c+inv=y;
    1/c-mu=beta*((alpha*y(+1)/k+1-delta)/c(+1)-(1-delta)*mu(+1));
    [name='floor',relax='INV'] mu=0;
    [name='floor',bind='INV'] inv=phi*STEADY_STATE(inv);
end;

steady_state_model;
    z=0;
    k=(alpha/(1/beta-1+delta))^(1/(1-alpha));
    y=k^alpha;
    inv=delta*k;
    c=y-inv;
    mu=0;
end;

occbin_constraints;
    name 'INV';
    bind inv < phi*STEADY_STATE(inv)-1e-9;
    relax mu < -1e-9;
end;

shocks(surprise);
    var eps;
@#ifdef LATER
    periods 1,3;
    values (-.35),(.25);
@#else
    periods 1;
    values (-.35);
@#endif
end;
steady;
occbin_setup;
occbin_solver(simul_periods=60);
