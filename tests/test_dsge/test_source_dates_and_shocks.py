"""Date indexes and stochastic declarations must survive source parsing."""

import numpy as np
import pytest

from puremacro.dsge import inspect_mod, parse_mod, read_mod


@pytest.mark.parametrize("rhs", [
    "x(-.5)", "x(+1.9)", "x(1.2)", "x(1e999)", "z(-1.1)", "expectation(-.1)(x)",
])
def test_fractional_or_nonfinite_dates_cannot_enter_legacy_parser(rhs):
    source = f"var x; model; # z=x; x=.5*{rhs}; end;"
    assert inspect_mod(source).coverage == "incomplete"
    for load in (parse_mod, read_mod):
        with pytest.raises(ValueError, match="integer"):
            load(source)


@pytest.mark.parametrize("block", ["histval", "endval"])
def test_fractional_boundary_date_does_not_become_current(block):
    source = f"var x; model; x=x(-1); end; {block}; x(-.5)=3; end;"
    with pytest.raises(ValueError, match="integer"):
        parse_mod(source)


@pytest.mark.parametrize("date", ["-1", "-1.0", "-1e0"])
def test_integral_timing_and_fractional_function_arguments(date):
    source = f"var x; model; x=exp(-.5)*x({date}); end;"
    model = read_mod(source)
    assert model.timing["x"] == (-1, 0)
    np.testing.assert_allclose(model.residuals([20], [2], [3], []), [2 - 3*np.exp(-.5)])


MODEL = "var x y; varexo e u; model; x=.5*x(-1)+e; y=.3*y(-1)+u; end;"


@pytest.mark.parametrize("decl", [
    "var e; stderr .2; var e; stderr .1;",
    "var e=.04; var e=.01;",
    "var e=.04; var e; stderr .1;",
    "var e=.04; var e,u=.001; var u,e=.002;",
    "var e=.04; corr e,u=.1; corr e,u=.2;",
    "var e=.04; corr e,u=.1; var u,e=.002;",
])
def test_duplicate_moment_rejected_in_one_shocks_block(decl):
    source = MODEL + f"shocks; var u=.01; {decl} end;"
    for load in (parse_mod, read_mod):
        with pytest.raises(ValueError, match="duplicate"):
            load(source)


@pytest.mark.parametrize("command", ["", "stoch_simul(order=1);"])
def test_redeclaration_in_a_later_block_updates_only_that_moment(command):
    # Dynare 7.2 assigns the diagonal and off-diagonal entries in block order.
    source = MODEL + f"""
        shocks; var e=.04; var u=.01; corr e,u=.1; end;
        {command}
        shocks; var e; stderr .1; var u,e=.004; end;
    """
    for matrix in (parse_mod(source)["shock_cov"], read_mod(source).shock_cov):
        np.testing.assert_allclose(matrix, [[.01, .004], [.004, .01]])


def test_correlation_uses_the_variances_when_its_block_closes():
    # Dynare 7.2 assigns both diagonal entries before applying corr. A later
    # block that only changes one diagonal leaves the covariance untouched.
    source = MODEL + """
        parameters sigma; sigma=.2;
        shocks; corr e,u=.1; var e; stderr sigma; var u=.01; end;
        shocks; var e=.09; end;
    """
    expected = [[.09, .002], [.002, .01]]
    np.testing.assert_allclose(parse_mod(source)["shock_cov"], expected)
    np.testing.assert_allclose(read_mod(source).shock_cov, expected)
    np.testing.assert_allclose(read_mod(source, params={"sigma": .4}).shock_cov,
                               [[.09, .004], [.004, .01]])
    # A replacement correlation uses both new variances. A subsequent
    # diagonal change again preserves the last off-diagonal entry.
    source += """
        shocks; var u=.04; corr u,e=.5; end;
        shocks; var u=.09; end;
    """
    np.testing.assert_allclose(read_mod(source).shock_cov, [[.09, .03], [.03, .09]])
    replaced = source + "shocks(overwrite); var e=.01; var u=.04; end;"
    np.testing.assert_allclose(read_mod(replaced).shock_cov, np.diag([.01, .04]))


def test_ordered_experiments_keep_the_previous_covariance():
    model = read_mod(MODEL + """
        initval; x=0; y=0; end;
        shocks; var e=.04; var u=.01; corr e,u=.1; end;
        simul(periods=4);
        shocks; var e=.09; end;
        simul(periods=4);
    """)
    first, second = model.execute_mod_commands().invocations
    np.testing.assert_allclose(first.effective_options["input_state"]["covariance"],
                               [[.04, .002], [.002, .01]])
    np.testing.assert_allclose(second.effective_options["input_state"]["covariance"],
                               [[.09, .002], [.002, .01]])
