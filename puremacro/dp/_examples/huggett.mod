// Endowments are in units of the consumption good. No aggregate borrowing.
parameters beta gamma rho sigma debt;
beta=.94; gamma=2; rho=.80; sigma=.20; debt=1;
household;
    state a = -debt + (40+debt)*linspace(0,1,200)^2;
    exogenous z = rouwenhorst(rho,sigma,3);
    choose a(+1);
    c = (1+r)*a + exp(z) - a(+1);
    maximize crra(c,gamma);
end;
equilibrium;
    0 = aggregate(a);
end;
solve(method=egm, bracket=[-.05,.06]);
