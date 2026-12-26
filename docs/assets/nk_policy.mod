// A quarterly New Keynesian model in levels, with rates in decimal units.
var gap inflation rate demand;
varexo eps;
parameters real_rate beta pi_bar rho kappa phi;
real_rate = .01;
beta = .99;
pi_bar = .005;
rho = .8;
kappa = .1;
phi = 1.5;

model;
    # neutral = 1/beta - 1;
    [name='Demand'] demand = rho*demand(-1) + eps;
    [name='IS'] gap = gap(+1) - (rate - inflation(+1) - neutral) + demand;
    [name='Phillips'] inflation - pi_bar = beta*(inflation(+1) - pi_bar) + kappa*gap;
    [name='Taylor rule'] rate = neutral + pi_bar + phi*(inflation - pi_bar);
end;

steady_state_model;
    beta = 1/(1 + real_rate);
    gap = 0;
    demand = 0;
    inflation = pi_bar;
    rate = real_rate + pi_bar;
end;

initval;
    gap = 0;
    demand = 0;
    inflation = 0;
    rate = 0;
end;

model_info;
steady;
resid;
check;
model_diagnostics;
shocks;
    var eps; stderr .01;
end;
stoch_simul(order=1, irf=8, nograph) gap inflation rate demand;
