// Workers are unemployed, newly hired, or tenured. A payroll tax finances benefits.
// Search affects hiring. Tenure raises wages and protects against separation.
parameters beta b cost find sep;
beta=.95; b=.45; cost=.10; find=.55; sep=.12;
state status=[0,1,2];
discrete search=[0,1];
price tax=[0,.25];

bellman(name='Estimating job flows');
    choose search;
    wage = (status==1) + 1.3*(status==2);
    income = b*(status==0) + (1-tax)*wage;
    hire = .15 + (find-.15)*search;
    p0 = (status==0)*(1-hire) + (status==1)*sep + (status==2)*.5*sep;
    p2 = (status==1)*.25 + (status==2)*(1-.5*sep);
    maximize log(income) - cost*search;
end;
constraints; search <= (status==0); end;
transitions;
    status(+1) ~ categorical([p0,1-p0-p2,p2]);
end;
aggregates;
    U = (status==0);
    Senior = (status==2);
    Hires = (status==0)*(status(+1)==1);
    Payroll = wage;
end;
clear = tax*Payroll - b*U;
solve(method=policy_iteration, tol=1e-10, xtol=1e-12);
