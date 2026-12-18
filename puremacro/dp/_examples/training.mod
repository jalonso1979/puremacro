// 0 = unemployed, 1 = basic job, 2 = skilled job.
// Training and search affect tomorrow's employment. Both cost resources today.
parameters beta benefit fee effort_cost;
beta=.94; benefit=.50; fee=.19; effort_cost=1.2;
state grade = [0,1,2];
discrete train = [0,1];
continuous search = [0,1];
bellman(name='Training and search');
    choose train, search;
    income = benefit*(grade==0) + (grade==1) + 1.6*(grade==2);
    p0 = (grade==0)*(.80-.50*search-.10*train) + (grade>0)*.10;
    p2 = (grade==0)*(.04+.03*search+.12*train)
       + (grade==1)*(.08+.10*search+.20*train) + (grade==2)*.84;
    maximize income - fee*train - effort_cost*search^2/2;
end;
constraints; train <= (grade<2); end;
transitions;
    grade(+1) ~ categorical([p0, 1-p0-p2, p2]);
end;
aggregates;
    unemployment = (grade==0);
    mobility = (grade(+1)>grade);
    training = train;
end;
solve(method=policy_iteration, tol=1e-10);
