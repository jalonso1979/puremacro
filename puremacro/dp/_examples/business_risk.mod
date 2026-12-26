// Permanent patience types and uninsurable mean-zero business returns.
// US 2022 PWT factor share and depreciation, SCF positive business equity incidence.
parameters beta patient weight fraction risk probability gamma rho sigma alpha delta A amax nodes;
beta = .85; patient = .91; weight = .20;
fraction = .12806132464574; risk = .06; probability = .20;
gamma = 2; rho = .95; sigma = .28; alpha = .42381685972213745; delta = .04700671136379242;
A = 1; amax = 1600; nodes = 420;

household;
    state a = amax*linspace(0,1,nodes)^2;
    exogenous z = rouwenhorst(rho,sigma,3);
    choose a(+1);
    c = (1+r)*a + w*exp(z) - a(+1);
    maximize crra(c,gamma);
end;

firm;
    Y = A*K^alpha*L^(1-alpha);
    r = alpha*Y/K - delta;
    w = (1-alpha)*Y/L;
end;

equilibrium;
    K = aggregate(a);
    L = aggregate(exp(z));
end;

risk_types;
    betas = [beta, patient];
    weights = [1-weight, weight];
    owner_share = fraction;
    return_sd = risk;
    high_prob = probability;
end;

solve(method=egm, tol=1e-7);
