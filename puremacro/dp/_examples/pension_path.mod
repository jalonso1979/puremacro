// One entrant per year. Reference wages, returns and taxes are replaced in equilibrium.
parameters new_base nodes ceiling benefit productivity_scale;
productivity_scale = 1.5;
new_base = 0.34;
nodes = 121; ceiling = 6; benefit = 0.30;

lifecycle;
    first_age = 58;
    eligibility = 62;
    mandatory = 66;
    survival = [0.995, 0.99, 0.985, 0.98, 0.97, 0.965, 0.96,
                0.95, 0.93, 0.90, 0.87, 0.84, 0.80, 0];
    productivity = markov([0.7, 1.3], [0.83, 0.17; 0.22, 0.78]);
    initial = [0.55, 0.45];
    efficiency = [1, 1, 1, 0.98, 0.95, 0.93, 0.88, 0.80, 0, 0, 0, 0, 0, 0];
    wage = 1;
    gross_return = 1.025;
    tax = 0.12;
    pension = benefit;
    claim_factors = [1, 1.07, 1.14, 1.21, 1.28];
    beta = 0.97;
    gamma = 2;
    chi = 4;
    nu = 2;
    assets = linspace(0, ceiling, nodes);
    initial_assets = 0;
end;
pension_ge;
    alpha = 0.32;
    depreciation = 0.08;
    tfp = productivity_scale;
end;
solve;
transition;
    pension = new_base;
    periods = 28;
    start = 0;
    protect = false;
end;
