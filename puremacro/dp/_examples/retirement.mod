// At the start of each working period the household can retire permanently.
// Wealth pays no interest. Retirement benefits and leisure start immediately.
parameters beta wage pension leisure;
beta = .95; wage = [2.4, 2.2, 1.8, 1.4, 1.0]; pension = 1; leisure = .45;
state assets = linspace(0, 4, 17);
state retired = [0, 1];
discrete retire = [0, 1];
horizon = 5;
bellman(name='Saving and irreversible retirement');
  choose assets(+1), retire;
  c = assets + (1-retire)*wage + retire*pension - assets(+1);
  maximize log(c) + leisure*retire;
end;
transitions; retired(+1) = retire; end;
constraints; retire >= retired; c > 0; end;
solve(method=vfi);
