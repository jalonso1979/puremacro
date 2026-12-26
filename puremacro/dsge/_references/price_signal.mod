// Quarterly GDP deflator inflation, Smets and Wouters (2007), authors' vintage.
// Observe a persistent inflation component with transitory measurement error.
var trend_infl infl gap;
varexo e;
parameters rho mu;
rho=.8;
mu=.7;
model(linear);
    trend_infl=(1-rho)*mu+rho*trend_infl(-1)+e;
    infl=trend_infl;
    gap=trend_infl-mu;
end;
shocks;
    var e; stderr .3;
end;
varobs infl;
estimated_params;
    rho,.8;
    stderr e,.3;
    stderr infl,.2;
end;
estimation(datafile=historical,order=1,mode_compute=0,mh_replic=0,cova_compute=0,
           first_obs=41,nobs=116,presample=4,lik_init=1,nograph,
           filtered_vars,smoother,forecast=8) gap infl;
