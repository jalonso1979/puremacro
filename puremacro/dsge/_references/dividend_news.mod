// A firm prices a perpetual cash flow and accumulates productive capacity.
// Information arrives at dates 1, 3 and 6. Payment dates need not coincide.
var q (long_name='Asset price') k (long_name='Installed capacity');
varexo d;
parameters beta rho;
beta = .9;
rho = .6;
model;
    [name='Discounted dividends'] q = d + beta*q(+1);
    [name='Capacity adjustment'] k = rho*k(-1) + (1-rho)*q;
end;
steady_state_model;
    q = d/(1-beta);
    k = q;
end;
initval;
    d = 1;
end;
steady;
check;
shocks;
    var d;
    periods 5, 8;
    values 1.2, 1.4;
end;
@#ifndef NO_REVISIONS
shocks(learnt_in=3);
    var d;
    periods 5;
    add .3;
end;
endval(learnt_in=6);
    d = 1.1;
end;
@#endif
perfect_foresight_with_expectation_errors_setup(periods=12);
perfect_foresight_with_expectation_errors_solver;
rplot q k;
