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
