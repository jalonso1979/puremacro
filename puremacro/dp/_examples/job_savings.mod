// Six remaining periods. Search today changes next period's job prospects.
// Employment is observed before choosing the new asset position and effort.
parameters beta gross benefit wages nodes;
beta=.96; gross=1.02; benefit=.55; nodes=21;
wages=[1.1,1.15,1.2,1.25,1.2,1.1];
horizon=6;
survival=[1,1,1,1,1,0];
state assets=linspace(0,3,nodes);
state job=[0,1];
continuous search=[0,1];
bellman(name='Saving while looking for work');
    choose assets(+1), search;
    income=job*wages + (1-job)*benefit;
    c=gross*assets + income - assets(+1);
    employed=job*.93 + (1-job)*(.15+.60*search);
    maximize log(c) - .7*search^2;
end;
constraints; c>0; end;
transitions; job(+1) ~ categorical([1-employed, employed]); end;
solve(method=vfi);
