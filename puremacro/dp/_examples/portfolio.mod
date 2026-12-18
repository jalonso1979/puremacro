// An illiquid asset a and liquid bonds b. Low and high productivity.
parameters beta gamma r_b r_a w chi_0 chi_1 a_bar na nb;
beta=.98; gamma=1; r_b=.005; r_a=.0125; w=1;
chi_0=1; chi_1=1; a_bar=.25; na=12; nb=12;
state a=40*linspace(0,1,na)^2;
state b=10*linspace(0,1,nb)^1.5;
exogenous z=markov([.5,1.5],[[.95,.05],[.10,.90]]);
bellman(name='Portfolio adjustment');
    choose a(+1), b(+1);
    d=a(+1)-(1+r_a)*a;
    chi=chi_0/(1+chi_1)*abs(d)*(abs(d)/(a+a_bar))^chi_1;
    c=(1+r_b)*b+(1+r_a)*a+w*z-a(+1)-b(+1)-chi;
    maximize crra(c,gamma);
end;
constraints; c>0; end;
aggregates; C=c; A=a; B=b; end;
solve(method=egm,tol=1e-8);
