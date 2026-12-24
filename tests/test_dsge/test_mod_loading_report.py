"""Loaders name what they leave out, and read a model file without running it."""
from __future__ import annotations

import ast
import math
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import puremacro
import puremacro as pm
from puremacro.dsge import load_mod, parse_mod, read_mod, solve_ms_dsge
from puremacro.dsge._parser import parse_mod_to_dag
from puremacro.dsge.build import ModelError

_PACKAGE = Path(puremacro.__file__).parent

NK = """
var y infl r u; varexo e; parameters beta kappa phi rho;
beta = .99; kappa = .1; phi = 1.5; rho = .5;
model;
  y = y(+1) - (r - infl(+1)) + u;
  infl = beta*infl(+1) + kappa*y;
  r = phi*infl;
  u = rho*u(-1) + e;
end;
initval; y = 0; infl = 0; r = 0; u = 0; end;
shocks; var e; stderr .01; end;
"""


def _impact(phi: float) -> float:
    """y(0) after a unit shock, by undetermined coefficients (u is AR(1), rho=.5).

    With y = a u and infl = b u: b(1 - beta rho) = kappa a and
    a(1 - rho) = -(phi - rho) b + 1.
    """
    slope = .1 / (1 - .99 * .5)
    return 1 / (1 - .5 + (phi - .5) * slope)


@pytest.mark.parametrize("statement,shown", [
    ("set_param_value('phi',3.0);", "set_param_value('phi',3.0);"),
    ("M_.params(3) = 3.0;", "M_.params(3) = 3.0;"),
    ("stoch_simul(ordr=2);", "unknown stoch_simul option 'ordr', did you mean order?"),
    ("stoch_simull(order=1);", "stoch_simull(order=1);"),
    ("stoch_simul(order=1, loglinear);", "option 'loglinear' is not applied"),
])
def test_statements_that_are_not_executed_are_reported(statement, shown):
    for reader in (load_mod, read_mod):
        with pytest.warns(UserWarning, match="does not execute these statements") as caught:
            model = reader(NK + statement)
        assert any(shown in str(w.message) and "line 12" in str(w.message) for w in caught)
        solved = model if reader is load_mod else model.solve()
        np.testing.assert_allclose(solved.irf("e", 0)["y"], _impact(1.5), rtol=1e-10)


def test_reporting_commands_and_comments_are_not_reported():
    text = "/* a\nblock\ncomment */" + NK + "check; resid; model_diagnostics; % set_param_value\n steady;"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_mod(text)
        read_mod(text)


def test_script_code_is_reported_only_when_it_touches_the_model():
    text = NK + "a = 4; [b, c] = max(a); while a > 1; a = a/2; end;"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_mod(text)
        load_mod(_PACKAGE / "dsge" / "_references" / "sw07_pfeifer.mod")
    for loop in ("for i = 1:3; M_.params(3) = i; end;", "if 1; phi = 3; end;"):
        with pytest.warns(UserWarning, match="does not execute these statements"):
            load_mod(NK + loop)


def test_misspelled_declaration_names_the_statement():
    text = NK.replace("parameters beta", "paramters beta")
    for reader in (load_mod, read_mod):
        with pytest.warns(UserWarning, match="paramters"), pytest.raises(ModelError, match="line 2 mentions it"):
            reader(text)


def test_misspelled_block_is_reported_with_its_consequence():
    with pytest.warns(UserWarning, match="structured .mod parser could not read this file.*shoks"):
        model = load_mod(NK.replace("shocks;", "shoks;"))
    # Without the block no variance is declared, and moments say so.
    with pytest.warns(UserWarning, match="declares no variance for its shocks"):
        model.theoretical_moments()


@pytest.mark.parametrize("call", [
    lambda p: load_mod(NK, params=p), lambda p: read_mod(NK, params=p),
    lambda p: load_mod(NK).solve(params=p), lambda p: load_mod(NK).steady(params=p),
], ids=["load_mod", "read_mod", "solve", "steady"])
def test_unknown_parameter_override_is_an_error(call):
    with pytest.raises(ModelError, match=r"Unknown parameters: 'phi_pi'"):
        call({"phi_pi": 3.0})
    with pytest.raises(ModelError, match="did you mean 'kappa'"):
        call({"kapa": 3.0})


def test_override_of_a_shock_scale_is_not_silent():
    text = NK.replace("rho;", "rho sig;").replace("rho = .5;", "rho = .5; sig = .01;").replace(
        "stderr .01", "stderr sig")
    for call in (lambda p: load_mod(text, params=p), lambda p: load_mod(text).solve(params=p)):
        with pytest.warns(UserWarning, match=r"changes \['sig'\], which the shocks block uses"):
            kept = call({"sig": .05})
        np.testing.assert_allclose(kept._shock_cov, [[1e-4]])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            call({"sig": .01, "phi": 2.0})
            load_mod(text, params={"sig": .05}, shock_cov=np.array([[.0025]]))
    np.testing.assert_allclose(read_mod(text, params={"sig": .05}).solve()._shock_cov, [[.0025]])


def test_known_override_reaches_the_solution():
    np.testing.assert_allclose(load_mod(NK, params={"phi": 3.0}).irf("e", 0)["y"], _impact(3.0), rtol=1e-10)


REGIMES = """
markov_switching;
  num_regimes = 2;
  transition_matrix = [0.95, 0.05; 0.10, 0.90];
  param phi = [2.0, 1.2];
end;
"""


def test_regime_block_is_not_dropped_silently(tmp_path):
    path = tmp_path / "nk.mod"
    path.write_text(NK + REGIMES)
    for solve in (lambda: load_mod(NK + REGIMES), lambda: read_mod(NK + REGIMES).solve(),
                  lambda: pm.load(path).solve()):
        with pytest.warns(UserWarning, match="markov_switching block, which this route does not use"):
            constant = solve()
        np.testing.assert_allclose(constant.irf("e", 0)["y"], _impact(1.5), rtol=1e-10)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        read_mod(NK + REGIMES)       # Reading alone drops nothing.
        solve_ms_dsge(NK + REGIMES)  # The route that uses the block.


# ---------------------------------------------------------------------------
# steady_state_model
# ---------------------------------------------------------------------------

GROWTH = """
var c k; varexo e; parameters alpha beta; alpha = .36; beta = .95;
model; [name='euler'] 1/c = beta/c(+1)*alpha*k^(alpha-1); [name='resources'] c + k = exp(e)*k(-1)^alpha; end;
steady_state_model; k = (alpha*beta)^(1/(1-alpha)); {consumption} end;
shocks; var e; stderr .01; end;
"""


def test_wrong_analytical_steady_state_is_announced_and_kept():
    # Dynare 7.2 stops: "The steadystate file did not compute the steady state".
    text = GROWTH.format(consumption="c = k^alpha;")
    capital = (.36 * .95) ** (1 / .64)
    with pytest.warns(UserWarning, match="does not solve the model: equation 'resources'"):
        model = load_mod(text)
    np.testing.assert_allclose(model.steady_state["c"], capital**.36 - capital, rtol=1e-8)
    rejected = model.steady_state_info["rejected_steady_state_model"]
    np.testing.assert_allclose(rejected["values"]["c"], capital**.36)
    np.testing.assert_allclose(rejected["max_residual"], capital, rtol=1e-12)
    with pytest.warns(UserWarning, match="does not solve the model"):
        steady = read_mod(text).steady()
    np.testing.assert_allclose(steady["c"], capital**.36 - capital, rtol=1e-8)
    for command in ("steady;", "stoch_simul(order=1, irf=0);"):
        with pytest.warns(UserWarning, match="does not solve the model"):
            read_mod(text + command).execute_mod_commands()


def test_unassigned_variable_of_the_block_is_named():
    text = ("var x y; varexo e; model; x = .5*x(-1) + e; y = 2 + x; end; "
            "steady_state_model; x = 0; end; shocks; var e; stderr 1; end;")
    with pytest.warns(UserWarning, match=r"off by 2 .*assigns no value to \['y'\]"):
        model = load_mod(text)
    np.testing.assert_allclose(model.steady_state["y"], 2.0)


def test_right_analytical_steady_state_is_silent():
    text = GROWTH.format(consumption="c = k^alpha - k;") + "steady; stoch_simul(order=1, irf=0);"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_mod(text)
        read_mod(text).execute_mod_commands()


# ---------------------------------------------------------------------------
# A model file cannot reach Python
# ---------------------------------------------------------------------------

AR1 = ("var x; varexo e; parameters rho; rho = {value}; model; x = rho*x(-1) + {factor}e; end; "
       "initval; x = {start}; end; shocks; var e; stderr {size}; end;")
HOSTILE = [
    dict(value="(1).__class__.__bases__[0].__subclasses__().__len__()"),
    dict(value="__import__('os').getpid()"),
    dict(value="np.e"), dict(value="open(1.5)"), dict(value="exit(2.5)"),
    dict(factor="(1).real*"), dict(factor="__import__('os').getpid()*"), dict(factor="exit(2.5)*"),
    dict(size="(1).real"), dict(size="exit(2.5)"),
    dict(start="(1).real"), dict(start="exit(2.5)"),
]


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("change", HOSTILE, ids=[next(iter(h.values())) for h in HOSTILE])
def test_attribute_access_and_builtins_are_refused(change, legacy, monkeypatch):
    if legacy:
        def unavailable(*args, **kwargs):
            raise RuntimeError("structured parser unavailable")
        monkeypatch.setattr("puremacro.dsge.dynare.parse_mod_to_dag", unavailable)
    fields = {**dict(value=".5", factor="", size="1", start="0"), **change}
    if "start" in change and not legacy and "exit" in fields["start"]:
        pytest.skip("initval lines that cannot be evaluated are only a missing guess")
    # SystemExit would escape this block: it is not an Exception.
    with pytest.raises(Exception):
        load_mod(AR1.format(**fields))


def test_legacy_reader_solves_an_ordinary_file(monkeypatch):
    def unavailable(*args, **kwargs):
        raise RuntimeError("structured parser unavailable")

    monkeypatch.setattr("puremacro.dsge.dynare.parse_mod_to_dag", unavailable)
    with pytest.warns(UserWarning, match="legacy reader"):
        model = load_mod(NK.replace("rho = .5;", "rho = sqrt(.25);"))
    np.testing.assert_allclose(model.irf("e", 0)["y"], _impact(1.5), rtol=1e-8)
    np.testing.assert_allclose(model._shock_cov, [[1e-4]])


OBSERVED = """
var x y; varexo e u; parameters rho sig; varobs y; rho = .5; sig = .1;
model; x = rho*x(-1) + e; y = x + u; end; initval; x = 0; y = 0; end;
{blocks}
{script}
"""
BLOCKS = [
    ("shocks; var e; stderr sig; var u; stderr .1; end; sig = .7;", [.01, .01], {}, None),
    ("shocks; var e; stderr sig; var u; stderr .1; var y; stderr .05; end;", [.01, .01], {"y": .05}, None),
    ("shocks; var e; stderr sig; var u; stderr .1; end; sig = .2; shocks; var u; stderr sig; end;",
     [.01, .04], {}, None),
    ("shocks; var e; periods 1:3; values .1 .2 .2; end;", [0, 0], {}, {"e": ([1, 2, 3], [.1, .2, .2])}),
]


@pytest.mark.filterwarnings("ignore:parse_mod. the (shocks|structured):UserWarning")
@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("blocks,variances,measured,dated", BLOCKS)
def test_both_readers_give_a_shocks_block_the_same_meaning(
    blocks, variances, measured, dated, legacy, monkeypatch,
):
    if legacy:
        def unavailable(*args, **kwargs):
            raise RuntimeError("structured parser unavailable")
        monkeypatch.setattr("puremacro.dsge.dynare.parse_mod_to_dag", unavailable)
    parsed = parse_mod(OBSERVED.format(blocks=blocks, script=""))
    np.testing.assert_allclose(parsed["shock_cov"], np.diag(variances), atol=1e-17)
    assert parsed["measurement_error"] == measured
    declared = parsed["options"].get("anticipated_shocks") or None
    assert (declared and {k: (v["periods"], v["values"]) for k, v in declared.items()}) == dated


@pytest.mark.parametrize("script", [
    "stoch_simul(order=1, irf=0); m1 = oo_.mean(1);",
    "n = M_.endo_nbr; half_life = log(.5)/log(rho) + oo_.var(1, 1);",
])
def test_script_variables_do_not_send_the_file_to_the_legacy_reader(script):
    text = OBSERVED.format(blocks=BLOCKS[2][0], script=script)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = load_mod(text, order=1)
    np.testing.assert_allclose(model._shock_cov, np.diag([.01, .04]))
    assert getattr(model, "_dag", None) is not None


@pytest.mark.parametrize("block,shown", [
    ("irf_calibration; y(1:2), e, +; end; moment_calibration; y, y, [.5, 1.5]; end;", None),
    ("verbatim; a = 1; if a > 0, disp(a); end; end;", None),
    ("verbatim; set_param_value('rho', .9); end;", "verbatim;"),
    ("results.y = oo_.irfs.y_e;", None),
    ("homotopy_setup; rho, .1, .5; end;", "homotopy_setup;"),
    # Its lines would otherwise read as declarations.
    ("heteroskedastic_shocks; var e; periods 1; values .1; end;", "heteroskedastic_shocks;"),
])
def test_an_unused_block_is_one_entry_and_only_when_it_matters(block, shown):
    text = OBSERVED.format(blocks=BLOCKS[0][0], script=block)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = load_mod(text, order=1)
    messages = [str(w.message) for w in caught]
    if shown is None:
        assert messages == []
    else:
        assert len(messages) == 1
        entries = messages[0].split("in the result: ")[1].split(". A misspelled")[0].split("; line ")
        assert len(entries) == 1 and shown in entries[0]
    np.testing.assert_allclose(model._shock_cov, np.diag([.01, .01]))


def test_solving_at_other_parameters_reports_a_block_that_fails_there():
    # The block is right at rho = .5 only: k = 1/(1 - rho).
    text = """var k; varexo e; parameters rho; rho = .5; model; k = rho*k(-1) + 1 + e; end;
    steady_state_model; k = 2; end; shocks; var e; stderr 1; end;"""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = load_mod(text)
        np.testing.assert_allclose(model.solve(params={"rho": .5}).steady_state["k"], 2)
    with pytest.warns(UserWarning, match="equation 'equation 1' is off by 0.6"):
        moved = model.solve(params={"rho": .8})
    np.testing.assert_allclose(moved.steady_state["k"], 5, rtol=1e-8)


@pytest.mark.parametrize("reader", ["load_mod", "read_mod", "legacy"])
def test_numpy_scalars_written_into_the_text_are_numbers(reader, monkeypatch):
    # f"{value!r}" gives np.float64(0.05) under NumPy 2.
    text = AR1.format(value=f"{np.float64(-.3)!r}", factor=f"{np.float32(2)!r}*",
                      start=f"{np.float64(0)!r}", size=f"{np.float64(.05)!r}")
    assert "np.float64(0.05)" in text or np.__version__.startswith("1.")
    if reader == "legacy":
        def unavailable(*args, **kwargs):
            raise RuntimeError("structured parser unavailable")
        monkeypatch.setattr("puremacro.dsge.dynare.parse_mod_to_dag", unavailable)
        with pytest.warns(UserWarning, match="legacy reader"):
            model = load_mod(text)
    else:
        model = load_mod(text) if reader == "load_mod" else read_mod(text).solve()
    np.testing.assert_allclose(model._shock_cov, [[.0025]])
    np.testing.assert_allclose(model.irf("e", 2)["x"], [2, -.6, .18])


_BUNDLED = sorted((_PACKAGE / "dsge" / "_references").rglob("*.mod"))


@pytest.mark.parametrize("path", _BUNDLED, ids=lambda p: p.stem)
def test_bundled_files_keep_their_calibration(path):
    """Each parameter against an evaluator that shares no code with the reader."""
    text = re.sub(r"/\*.*?\*/", "", path.read_text(), flags=re.S)
    text = re.sub(r"(//|%).*", "", text)
    outside = re.sub(
        r"\b(model|initval|endval|histval|steady_state_model|shocks|estimated_params\w*|hetagent_block)\b"
        r"\s*(\([^)]*\))?\s*;.*?\bend\s*;", "", text, flags=re.S)
    declared = set(re.findall(r"[A-Za-z_]\w*", " ".join(re.findall(
        r"\bparameters\b([^;]*);", re.sub(r"\$[^$]*\$|\([^)]*\)", " ", outside)))))
    functions = {name: getattr(math, name) for name in ("exp", "log", "sqrt")}
    expected: dict[str, float] = {}
    for name, value in re.findall(r"(?:^|;)\s*([A-Za-z_]\w*)\s*=\s*([^;=]+)(?=;)", outside):
        if name in declared:
            expected[name] = float(eval(value.replace("^", "**"), {"__builtins__": {}}, {**functions, **expected}))
    parsed = parse_mod_to_dag(path.read_text(), base_dir=path.parent).parameter_values
    assert expected == {k: v for k, v in parsed.items() if k in declared}


def test_parse_mod_reports_the_declared_measurement_and_covariance_state():
    parsed = parse_mod(NK)
    np.testing.assert_allclose(parsed["shock_cov"], [[1e-4]])
    assert parsed["measurement_error"] == {}


TREND = """
var p mu; varexo e u; parameters r g q; r = 0.5; g = 0.7; q = 0.1;
model(linear); p = p(-1) + mu + e; mu = r*mu(-1) + u; end;
steady_state_model; p = 0; mu = 0; end;
shocks; var e; stderr 0.3; var u; stderr 0.3; end;
varobs p mu;
observation_trends;
  p (g);      // growth
  mu (q/3);
end;
estimated_params; r, beta_pdf, 0.5, 0.1; {row}stderr e, inv_gamma_pdf, 0.3, 1; end;
"""


def _trend_warning(reader, text, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = reader(text, **kwargs)
    said = [str(w.message) for w in caught if "observation_trends" in str(w.message)]
    assert len(said) == 1
    return said[0], model


@pytest.mark.parametrize("reader", [load_mod, read_mod])
def test_observation_trends_block_names_the_argument_that_does_its_work(reader):
    said, _ = _trend_warning(reader, TREND.format(row=""))
    assert said.startswith(f"{reader.__name__} does not apply the observation_trends block "
                           "(line 7: observation_trends; p (g); mu (q/3); end;). ")
    assert "Pass observation_trends={'p': 0.7, 'mu': 0.03333333333} to estimate(), smoother() and forecast()" in said
    assert "misspelled" not in said and "estimated_params" not in said
    # At the parameters of the call.
    assert "{'p': 0.2, 'mu': 0.03333333333}" in _trend_warning(reader, TREND.format(row=""), params={"g": 0.2})[0]
    # The same block in one line, and one that cannot be read.
    one_line = ("\nvar p; varexo e; parameters g; g = 0.7; model(linear); p = 0.5*p(-1) + e; end;\n"
                "observation_trends; p (g); end; shocks; var e; stderr 1; end; varobs p;")
    assert "(line 3: observation_trends; p (g); end;). Pass" in _trend_warning(reader, one_line)[0]
    unread = _trend_warning(reader, one_line.replace("p (g);", "p g;"))[0]
    assert "(line 3: observation_trends; p g; end;). Pass observation_trends={VARIABLE: SLOPE} to" in unread


def test_the_argument_of_the_trend_warning_gives_the_forecast_with_the_trend():
    """Data that are a trend of slope g plus an AR(1): the forecast is known in closed form."""
    said, model = _trend_warning(load_mod, """
        var p; varexo e; parameters r g; r = 0.5; g = 0.7;
        model(linear); p = r*p(-1) + e; end;
        shocks; var e; stderr 0.3; end;
        varobs p;
        observation_trends; p (g/2 + 0.35); end;""")
    trends = ast.literal_eval(re.search(r"observation_trends=(\{.*?\})", said).group(1))
    assert trends == {"p": 0.7}
    rng = np.random.default_rng(0)
    cycle = np.zeros(40)
    for t in range(1, 40):
        cycle[t] = 0.5 * cycle[t - 1] + 0.3 * rng.normal()
    data = pd.DataFrame({"p": 0.7 * np.arange(40) + cycle})
    ahead = np.arange(1, 5)
    np.testing.assert_allclose(model.forecast(4, data=data, observation_trends=trends).mean["p"],
                               0.7 * (39 + ahead) + 0.5 ** ahead * cycle[-1], rtol=1e-10)
    # Without the argument there is no trend, as the warning says.
    np.testing.assert_allclose(model.forecast(4, data=data).mean["p"], 0.5 ** ahead * data["p"].iloc[-1], rtol=1e-10)


@pytest.mark.parametrize("reader", [load_mod, read_mod])
def test_a_parameter_that_only_the_trend_uses_is_named(reader):
    estimated = TREND.format(row="g, normal_pdf, 0.7, 0.1; ")
    said, model = _trend_warning(reader, estimated)
    assert said.endswith("estimated_params lists g, which only this block uses: the data would not move it, and "
                         "its posterior would be its prior. Remove it from estimated_params.")
    # Not when the model, or a parameter of the model, uses it.
    for used in (estimated.replace("p = p(-1) + mu + e;", "p = p(-1) + mu + e + 0*g;"),
                 estimated.replace("q = 0.1;", "q = g/7;")):
        assert "estimated_params" not in _trend_warning(reader, used)[0]
    if reader is load_mod:
        # What the sentence says: wherever the search starts, the mode of g is the mean of its prior.
        rng = np.random.default_rng(1)
        data = pd.DataFrame({"p": 0.2 * np.arange(60) + rng.normal(size=60).cumsum(), "mu": rng.normal(size=60)})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = model.estimate(data, observation_trends={"p": 0.2}, initial_params={"g": 0.3},
                                 n_draws=8, burn_in=8, n_chains=1)
        assert fit.mode["g"] == pytest.approx(0.7, abs=1e-3)
