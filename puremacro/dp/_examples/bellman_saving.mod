// A theoretical two-state income process, with no simulated observations.
parameters beta gamma r nodes;
beta=.95; gamma=2; r=.02; nodes=121;
state a=20*linspace(0,1,nodes)^2;
exogenous z=markov([.7,1.3],[.85,.15;.25,.75]);

bellman(name='Saving against an income loss');
    choose c for a(+1);
    # cash=(1+r)*a+z;
    value V(a,z) = maximize crra(c,gamma) + beta*expect(V(a(+1),z(+1)));
end;
transitions;
    a(+1)=cash-c;
end;
constraints; c>0; end;
aggregates; A=a; C=c; end;
solve(method=egm,tol=1e-9);
