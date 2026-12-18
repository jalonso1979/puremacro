// Employment pays today. Effort affects tomorrow's employment probability.
parameters beta b cost sep;
beta = .95; b = .60; cost = .30; sep = .10;
state job = [0,1];
discrete effort = [0,1];
price tax = [0,.5];

bellman(name='Search with balanced unemployment insurance');
  choose effort;
  pay = job*(1-tax) + (1-job)*b;
  maximize pay - cost*effort;
end;
constraints; effort <= 1-job; end;
transitions;
  job(+1) ~ bernoulli(job*(1-sep) + (1-job)*(.2+.5*effort));
end;
aggregates; L = job; Search = effort; end;
clear = tax*L - b*(1-L);
solve(method=policy_iteration, equilibria=enumerate, ties=mix);
