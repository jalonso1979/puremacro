// Log utility and full depreciation. The exact saving rule is k = alpha*beta*y.
var y c k a;
varexo e;
parameters alpha beta rho;
alpha=.33; beta=.95; rho=.5;
model;
  [name='resources'] c+k=y;
  [name='production'] y=exp(a)*k(-1)^alpha;
  [name='Euler'] 1/c=beta*alpha*y(+1)/(k*c(+1));
  [name='productivity'] a=rho*a(-1)+e;
end;
steady_state_model;
  k=(alpha*beta)^(1/(1-alpha));
  y=k^alpha;
  c=y-k;
  a=0;
end;
shocks; var e; stderr .02; end;
stoch_simul(order=1,irf=12,nograph);
