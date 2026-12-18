// A firm tracks demand subject to quadratic adjustment costs.
// Its companion adds a lower and upper bound on capacity.
var k a;
varexo e;
parameters beta gamma rho kbar sigma;
beta=.94; gamma=1.2; rho=.45; kbar=.05; sigma=.02;
model;
    [name='demand'] a = rho*a(-1) + e;
    [name='adjustment'] k - kbar - a + gamma*(k-k(-1)) = beta*gamma*(k(+1)-k);
end;
steady_state_model;
    k=kbar;
    a=0;
end;
shocks; var e; stderr sigma; end;
stoch_simul(order=1,irf=12,nograph);
