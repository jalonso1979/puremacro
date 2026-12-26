// A demand contraction hits a rate floor and an investment floor.
// Rates and investment are deviations. A rebate offsets part of lost
// demand only when neither policy margin can adjust further.
var x pi r desired_r inv desired_inv g support;
varexo e policy_shock;
parameters beta kappa phi_pi phi_x rho_r rho share_i rebate rbar ibar;
beta=.99; kappa=.08; phi_pi=1.7; phi_x=.25; rho_r=.45;
rho=.75; share_i=.15; rebate=.05; ibar=.025;
@#ifdef RATE_ROOM
    rbar=.06;
@#else
    rbar=.0125;
@#endif
model(linear);
    g=rho*g(-1)+e;
    x=x(+1)-.5*(r-pi(+1))+g+share_i*inv+support;
    pi=beta*pi(+1)+kappa*x;
    desired_r=rho_r*r(-1)+(1-rho_r)*(phi_pi*pi+phi_x*x)+policy_shock;
    desired_inv=.6*x-.8*(r-pi(+1));
    [name='policy',relax='RATE'] r=desired_r;
    [name='policy',bind='RATE'] r=-rbar;
    [name='investment',relax='INV'] inv=desired_inv;
    [name='investment',bind='INV'] inv=-ibar;
    [name='relief',relax='RATE'] support=0;
    [name='relief',bind='RATE',relax='INV'] support=0;
    [name='relief',bind='RATE,INV'] support=-rebate*g;
end;

occbin_constraints;
   name 'RATE'; bind r < -rbar-1e-9; relax desired_r > -rbar+1e-9;
   name 'INV'; bind inv < -ibar-1e-9; relax desired_inv > -ibar+1e-9;
end;

shocks(surprise);
@#ifdef DATED
   var e; periods 1, 3, 6:7; values (-.04), (.035), (-.02);
   var policy_shock; periods 3, 5; values (-.02), (.01);
@#else
   var e; periods 1; values (-.04);
@#endif
end;
steady;
occbin_setup;
occbin_solver(simul_periods=40);
