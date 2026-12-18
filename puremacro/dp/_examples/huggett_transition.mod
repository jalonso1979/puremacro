// An endowment recession is announced before date-zero trading.
// Bonds pay the return agreed when issued. Their net supply is zero.
parameters beta gamma rho sigma debt E impact T nodes;
beta=.94; gamma=2; rho=.80; sigma=.20; debt=1;
E=1; impact=.95; T=80; nodes=200;
household;
    state a = -debt + (40+debt)*linspace(0,1,nodes)^2;
    exogenous z = rouwenhorst(rho,sigma,3);
    choose a(+1);
    c = (1+r)*a + E*exp(z) - a(+1);
    maximize crra(c,gamma);
end;
equilibrium;
    0 = aggregate(a);
end;
solve(method=egm, bracket=[-.05,.06], tol=1e-7);
transition;
    periods=T;
    endowment=E*[impact, 1+.6*(impact-1), 1+.2*(impact-1)];
    terminal_endowment=E;
    tail_tol=.001;
end;
