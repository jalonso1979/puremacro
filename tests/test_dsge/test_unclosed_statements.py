"""A statement without its ';' or a model without its 'end;' is named where it is."""
from __future__ import annotations

import pandas as pd
import pytest

from puremacro.dsge import load_mod, read_mod

TEXT = """var c k y a;
varexo e;
parameters beta alpha delta rho;
beta = 0.98; alpha = 0.3; delta = 0.03; rho = 0.8;
model;
  1/c = beta/c(+1)*(alpha*exp(a(+1))*k^(alpha-1) + 1 - delta);
  c + k = y + (1-delta)*k(-1);
  y = exp(a)*k(-1)^alpha;
  a = rho*a(-1) + e;
end;
initval; c = 1.4; k = 15; y = 2.2; a = 0; end;
steady;
shocks; var e; stderr 0.01; end;
"""


def _fails(text, reader=load_mod):
    with pytest.raises(ValueError) as caught:
        reader(text)
    return str(caught.value)


@pytest.mark.parametrize("reader", [load_mod, read_mod])
@pytest.mark.parametrize("line, statement, word, at", [
    (1, "var", "varexo", 2), (2, "varexo", "parameters", 3)])
def test_a_declaration_without_semicolon(reader, line, statement, word, at):
    rows = TEXT.splitlines()
    rows[line - 1] = rows[line - 1].rstrip(";")
    said = _fails("\n".join(rows), reader)
    assert f"missing ';' at the end of the {statement} statement. It goes before {word!r} on line {at}." in said
    assert "standard error" not in said


def test_the_model_can_be_the_word_that_follows():
    text = TEXT.replace("parameters beta alpha delta rho;\nbeta = 0.98; alpha = 0.3; delta = 0.03; rho = 0.8;",
                        "parameters beta alpha delta rho")
    assert _fails(text).startswith("Line 3, Col 1: missing ';' at the end of the parameters statement. "
                                   "It goes before 'model' on line 4.")


@pytest.mark.parametrize("reader", [load_mod, read_mod])
@pytest.mark.parametrize("after, word", [
    ("", "initval"),
    ("steady;\n", "steady"),
    ("steady(maxit=50);\n", "steady"),
    ("shocks; var e; stderr 0.01; end;\n", "shocks"),
    ("varobs y;\n", "varobs"),
    ("check;\n", "check"),
])
def test_a_model_without_end(reader, after, word):
    said = _fails(TEXT.replace("+ e;\nend;\n", "+ e;\n" + after), reader)
    assert f"missing 'end;' after the model. It goes before {word!r} on line 10." in said


@pytest.mark.parametrize("word", ["model", "steady", "shocks", "varexo", "parameters", "initval", "end"])
def test_words_of_dynare_that_name_variables_still_work(word):
    """Dynare reserves these words and PureMacro does not: such files have always run."""
    model = load_mod(f"var x\n  {word};\nvarexo e; parameters r; r = 0.5;\n"
                     f"model(linear); x = r*x(-1) + e; {word} = 2*x; end;\n"
                     "shocks; var e; stderr 1; end;")
    assert model.irf("e", 1).loc[1].to_dict() == pytest.approx({"x": 0.5, word: 1.0})


@pytest.mark.parametrize("word", ["model", "steady", "shocks", "varexo", "parameters", "simul", "osr"])
def test_such_a_word_is_a_name_also_inside_a_function(word):
    model = load_mod(f"var x\n  {word};\nvarexo e; parameters r; r = 0.5;\n"
                     f"model; x = r*x(-1) + e; exp({word}) = exp(2*x); end;\n"
                     "shocks; var e; stderr 1; end;")
    assert model.irf("e", 1).loc[1].to_dict() == pytest.approx({"x": 0.5, word: 1.0})


def test_a_word_on_the_line_of_its_declaration_is_a_name():
    """A parameter that nothing uses is not in any expression; a statement would begin a line."""
    model = load_mod("var x; varexo e; parameters r osr; r = 0.5;\n"
                     "model(linear); x = r*x(-1) + e; end;\nshocks; var e; stderr 1; end;")
    assert model.irf("e", 2)["x"].tolist() == pytest.approx([1.0, 0.5, 0.25])


def test_the_last_equation_can_lack_its_semicolon():
    text = TEXT.replace("a = rho*a(-1) + e;\n", "a = rho*a(-1) + e\n")
    pd.testing.assert_frame_equal(load_mod(text).irf("e", 3), load_mod(TEXT).irf("e", 3))


@pytest.mark.parametrize("reader", [load_mod, read_mod])
@pytest.mark.parametrize("after", [
    "\ninitval; c = 1.4; k = 15; y = 2.2; a = 0; end;\nsteady;\nshocks; var e; stderr 0.01; end;\n",
    "\nshocks; var e; stderr 0.01; end;\n",
    " shocks; var e; stderr 0.01; end;\n",
    "\nsteady;\nshocks;\nvar e; stderr 0.01;\nend;\n",
    "\nstoch_simul(order=1);\n",
    ",\nshocks; var e; stderr 0.01; end;\n",
    "\n",
])
def test_the_end_of_the_model_without_semicolon(reader, after):
    """The place is the 'end', not a word of the block that follows it."""
    said = _fails(TEXT.split("end;\n")[0] + "end" + after, reader)
    assert "Line 10, Col 1: missing ';' after the 'end' of the model." in said
    assert "missing 'end;'" not in said


def test_the_end_and_the_last_equation_without_semicolon():
    text = TEXT.replace("a = rho*a(-1) + e;\nend;\n", "a = rho*a(-1) + e\nend\n")
    assert _fails(text).startswith("Line 10, Col 1: missing ';' after the 'end' of the model.")


@pytest.mark.parametrize("reader", [load_mod, read_mod])
@pytest.mark.parametrize("line, statement, word", [(1, "var", "varexo"), (2, "varexo", "parameters")])
def test_a_declaration_without_semicolon_on_the_line_of_the_next(reader, line, statement, word):
    rows = TEXT.splitlines()
    rows[line - 1:line + 1] = [rows[line - 1].rstrip(";") + " " + rows[line]]
    said = _fails("\n".join(rows), reader)
    assert (f"Line {line}, Col 1: missing ';' at the end of the {statement} statement. "
            f"It goes before {word!r} on line {line}.") in said
    assert "standard error" not in said


@pytest.mark.parametrize("first, second", [
    ("parameters r", "var x z;"), ("var x z", "varobs x;"), ("var x z", "parameters r;"),
    ("var x", "var z;"), ("var x z", "predetermined_variables z;")])
def test_the_next_declaration_can_be_any_of_them(first, second):
    rest = [s for s in ("var x z;", "varexo e;", "parameters r;") if s.split()[0] != first.split()[0]]
    said = _fails(f"{' '.join(rest)}\n{first} {second}\nr = 0.5;\n"
                  "model(linear); x = r*x(-1) + e; z = x(-1); end;\nshocks; var e; stderr 1; end;")
    assert said.startswith(f"Line 2, Col 1: missing ';' at the end of the {first.split()[0]} statement. "
                           f"It goes before {second.split()[0]!r} on line 2.")


SHORT = ("var x z; varexo e; parameters r;\nr = 0.5;\n"
         "model(linear); x = r*x(-1) + e; z = x(-1); end;\nshocks; var e; stderr 1; end;")


def test_parameters_on_the_line_of_varexo_are_not_read_as_shocks():
    """They were, and the response of x to e was 1, 0, 0. It is 1, r, r^2."""
    assert load_mod(SHORT).irf("e", 2)["x"].tolist() == pytest.approx([1.0, 0.5, 0.25])
    said = _fails(SHORT.replace("varexo e; parameters r;", "varexo e parameters r;"))
    assert said.startswith("Line 1, Col 10: missing ';' at the end of the varexo statement. "
                           "It goes before 'parameters' on line 1.")


@pytest.mark.parametrize("word", ["var", "varexo", "parameters", "varobs", "predetermined_variables"])
def test_a_declaration_word_on_its_line_is_a_name_when_an_equation_uses_it(word):
    model = load_mod(f"var x {word} z;\nvarexo e; parameters r; r = 0.5;\n"
                     f"model(linear); x = r*x(-1) + e; z = x(-1); 2*x = {word}; end;\n"
                     "shocks; var e; stderr 1; end;")
    assert model.irf("e", 1).loc[1].to_dict() == pytest.approx({"x": 0.5, word: 1.0, "z": 1.0})


def test_a_declaration_word_that_ends_its_line_is_a_name():
    """A shock that nothing uses: a statement would have names after its first word."""
    model = load_mod(SHORT.replace("varexo e;", "varexo e parameters;"))
    assert list(model.shocks) == ["e", "parameters"]
    assert model.irf("e", 2)["x"].tolist() == pytest.approx([1.0, 0.5, 0.25])


@pytest.mark.parametrize("reader", [load_mod, read_mod])
@pytest.mark.parametrize("statement", ["parameters", "varexo"])
def test_a_declaration_without_semicolon_before_an_assignment(reader, statement):
    """The name that gets the value was read as one more name of the list."""
    rows = TEXT.splitlines()
    if statement == "varexo":
        rows[1:3] = rows[2], rows[1]
    rows[2] = rows[2].rstrip(";")
    said = _fails("\n".join(rows), reader)
    assert (f"Line 3, Col 1: missing ';' at the end of the {statement} statement. "
            "It goes before 'beta' on line 4.") in said
    assert "does not declare" not in said


def test_a_parameter_after_varexo_is_not_read_as_a_shock():
    """It was, with the value zero, and the response of x to e was 1, 0, 0. It is 1, r, r^2."""
    said = _fails(SHORT.replace("varexo e; parameters r;\nr = 0.5;", "parameters r; varexo e\nr = 0.5;"))
    assert said.startswith("Line 1, Col 24: missing ';' at the end of the varexo statement. "
                           "It goes before 'r' on line 2.")


def test_a_value_in_the_declaration_of_a_parameter():
    """Dynare has no such form: the names are declared first."""
    said = _fails(SHORT.replace("parameters r;\nr = 0.5;", "parameters r = 0.5;"))
    assert said.startswith("Line 1, Col 20: the parameters statement gives a value to 'r'. It only lists names: "
                           "end it with ';' and assign the value in a statement of its own.")


def test_a_variance_in_the_shocks_block_is_not_such_an_assignment():
    """Var(x) = 0.25/(1 - r^2)."""
    model = load_mod(SHORT.replace("var e; stderr 1;", "var e = 0.25;"))
    moments = model.stoch_simul(order=1, irf=0).theoretical_moments.moments
    assert moments.loc["x", "Variance"] == pytest.approx(1 / 3)
