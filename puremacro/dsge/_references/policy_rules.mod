// Cost-push stabilization. Define RAMSEY=1 to replace the rule with commitment.
@#ifndef RAMSEY
    @#define RAMSEY = 0
@#endif
var pi x u;
varexo e;
parameters bet kappa weight rho;
bet = .99;
kappa = .15;
weight = .25;
rho = .5;
@#if RAMSEY == 0
    parameters feedback;
    feedback = .25;
@#endif

model(linear);
    pi = bet*pi(+1) + kappa*x + u;
    u = rho*u(-1) + e;
    @#if RAMSEY == 0
        x = -feedback*pi;
    @#endif
end;
shocks;
    var e; stderr .1;
end;

@#if RAMSEY == 0
    optim_weights;
        pi 1;
        x weight;
    end;
    osr_params feedback;
    osr(order=1,irf=8,nograph) pi x;
@#else
    planner_objective -0.5*(pi^2 + weight*x^2);
    ramsey_model(planner_discount=bet);
    stoch_simul(order=1,irf=8,nograph) pi x;
@#endif
