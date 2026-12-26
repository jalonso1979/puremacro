// Stationary exchange economy. All parameters are illustrative model inputs.
// Asset a is the market value of consols. Bond b rolls over at par.
parameters beta gamma chi_0 chi_1 a_bar nodes B U;
beta=.95; gamma=1; chi_0=1; chi_1=1; a_bar=.25;
nodes=36; B=.09; U=.02;
two_asset_economy;
    output=1;
    bonds=B;
    consols=U;
    coupon=.03;
    bond_guess=.025;
    price_guess=1;
end;
state a=.8*linspace(0,1,nodes)^2;
state b=.9*linspace(0,1,nodes)^1.5;
exogenous z=markov([.8,1.2],[[.9,.1],[.1,.9]]);
bellman(name='Bonds and consols');
    choose a(+1), b(+1);
    d=a(+1)-(1+r_a)*a;
    chi=chi_0/(1+chi_1)*abs(d)*(abs(d)/(a+a_bar))^chi_1;
    c=(1+r_b)*b+(1+r_a)*a+w*z-a(+1)-b(+1)-chi;
    maximize crra(c,gamma);
end;
constraints; c>0; end;
solve(method=egm,tol=1e-9,xtol=1e-8,max_evals=40);
