// The machine earns operating profit at today's wear before replacement.
parameters beta cost wear_cost;
beta = 0.95; cost = 4; wear_cost = 1;
state wear = [0, 1, 2, 3, 4];
discrete replace = [0, 1];

bellman(name='Machine replacement');
  choose replace;
  profit = 5 - wear_cost*wear - cost*replace;
  maximize profit;
end;
transitions;
  wear(+1) = (1-replace)*min(wear+1, 4);
end;
solve(method=policy_iteration, tol=1e-10);
