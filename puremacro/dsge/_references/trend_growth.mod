// Capital accumulates in levels. Report capital per unit of technology.
var g;
varexo e;
parameters gross rho keep;
trend_var(growth_factor=g) A;
var(deflator=A) k;
var ratio;
gross = 1.02;
rho = .6;
keep = .9;

model;
    [name='Productivity growth'] g = (1-rho)*gross + rho*g(-1) + e;
    [name='Capital in levels'] k = keep*k(-1) + A;
    [name='Stationary intensity'] ratio = k/A;
end;

steady_state_model;
    g = gross;
    k = 1/(1-keep/g);
    ratio = k;
end;

shocks;
    var e; stderr .01;
end;
steady;
check;
stoch_simul(order=1,irf=8,nograph);
