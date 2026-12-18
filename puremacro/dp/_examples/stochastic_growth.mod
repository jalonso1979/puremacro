// Two productivity states, symmetric persistence and full depreciation.
parameters beta alpha nodes persistence spread;
beta=.95; alpha=.36; nodes=161; persistence=.90; spread=.12;
state k=geomspace(.01,2,nodes);
exogenous z=markov([1-spread,1+spread],[[persistence,1-persistence],[1-persistence,persistence]]);
bellman(name='Growth under persistent productivity risk');
    choose k(+1);
    y=z*k^alpha;
    c=y-k(+1);
    maximize log(c);
end;
constraints; c>0; end;
aggregates; K=k; C=c; Y=y; end;
solve(method=policy_iteration,tol=1e-10);
