// Annuitized saving, irreversible retirement and a balanced pension system.
// Time and age start at zero. Pension rates multiply the current wage.
parameters old_rate new_rate protect_old;
old_rate = .30;
new_rate = .20;
protect_old = false;

olg;
    beta = .92;
    efficiency = [1, 1.2, 1.3, .90, .48, 0];
    survival = [1, 1, .98, .95, .90, 0];
    leisure = .5;
    eligibility = 3;
    pension = old_rate;
    prices = production;
    productivity = 1;
    alpha = .32;
    delta = .15;
end;

reform;
    start = 1;
    pension = new_rate;
    protect = protect_old;
end;

solve(periods=60, tol=1e-9);
