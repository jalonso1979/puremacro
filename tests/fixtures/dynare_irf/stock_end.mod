var k y;
varexo e;
model;
  k = .9*k(-1) + e;
  y = k(-1);
end;
initval; k=0; y=0; end;
shocks; var e; stderr 1; end;
stoch_simul(order=1,irf=4,nograph);
