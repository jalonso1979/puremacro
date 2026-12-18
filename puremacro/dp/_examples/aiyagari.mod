// TFP falls by 5% on impact. Its path is announced at date zero.
parameters beta gamma rho sigma alpha delta A impact amax nodes T;
beta = .94; gamma = 2; rho = .80; sigma = .20;
alpha = .36; delta = .08; A = 1;
impact = .95; amax = 180; nodes = 240; T = 120;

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

solve(method=egm, tol=1e-7);
transition;
    periods = T;
    productivity = A*[impact, 1+.6*(impact-1), 1+.2*(impact-1)];
    terminal_productivity = A;
    tail_tol = .001;
end;
