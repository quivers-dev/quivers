"""What a notation declaration and an ambiguous quotation are refused for.

Each refusal is located at the declaration or token it concerns and names
the production; a declaration that reads is accepted, so every test below
fails on the one property it varies.
"""

from __future__ import annotations

import pytest

from quivers.dsl import parse
from quivers.dsl.notation.elaborate import notation_program, quote
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from tests.dsl.notation._support import LAMBDA_SOURCE, T, V


def _table(productions: str, relations: str = ""):
    source = LAMBDA_SOURCE + "\nnotation N for Lambda\n" + productions + relations
    program = notation_program(parse(source).statements, file="n.qvr")
    return program, program.table(("N",), file="n.qvr", line=0, col=0)


def _refused(productions: str, match: str, relations: str = "") -> QiecDiagnosticError:
    with pytest.raises(QiecDiagnosticError, match=match) as caught:
        _table(productions, relations)
    assert caught.value.code == "qiec-notation"
    return caught.value


LAM = '    lam : "λ" x ". " M => Lam(x. M)\n'


def test_a_readable_declaration_is_accepted() -> None:
    program, table = _table(LAM + '    app : M " " N [assoc=left] => App(M, N)\n')
    assert {p.name for p in table.productions} == {"lam", "app"}
    assert quote(program, ("N",), "λx. x").term() == T("Lam", V(0))


def test_a_hole_the_template_does_not_use_is_refused() -> None:
    error = _refused('    k : "K" M N => Fst(M)\n', "hole `N` is not used")
    assert error.line > 0


def test_a_parenthesis_token_is_refused() -> None:
    _refused('    p : "(" M ")" => Fst(M)\n', "parentheses group")


def test_the_context_turnstile_is_refused_as_a_token() -> None:
    _refused('    t : M "⊢" N => App(M, N)\n', "ends a quotation's context")


def test_a_token_that_mixes_names_and_symbols_is_refused() -> None:
    _refused('    t : "a+" M => Fst(M)\n', "neither a name")


def test_a_template_that_is_not_a_constructor_application_is_refused() -> None:
    _refused('    t : "id" M => M\n', "template is a constructor application")


def test_a_template_of_the_wrong_arity_is_refused() -> None:
    _refused('    t : "f" M => Fst(M, M)\n', "takes 1 arguments")


def test_a_binding_argument_without_its_binders_is_refused() -> None:
    _refused('    t : "f" M => Lam(M)\n', "binds 1 variable")


def test_one_operand_hole_alone_is_refused() -> None:
    _refused("    t : M => Fst(M)\n", "a shape of one operand hole")


def test_adjacent_operands_outside_juxtaposition_are_refused() -> None:
    _refused('    t : M N "!" => App(M, N)\n', "side by side")


def test_associativity_on_a_prefix_production_is_refused() -> None:
    _refused('    t : "f" M [assoc=left] => Fst(M)\n', "only an infix production")


def test_a_production_named_twice_is_refused() -> None:
    _refused(LAM + LAM, "declares production `lam` twice")


def test_two_productions_that_read_the_same_text_are_refused() -> None:
    _refused(LAM + '    lam2 : "λ" y ". " B => Lam(y. Fst(B))\n', "read the same text")


def test_a_cycle_of_precedence_relations_is_refused() -> None:
    _refused(
        LAM + '    app : M " " N [assoc=left] => App(M, N)\n'
        '    f : "fst " M => Fst(M)\n',
        "form a cycle",
        "    app > f\n    f > lam\n    lam > app\n",
    )


def test_one_level_with_two_associativities_is_refused() -> None:
    _refused(
        '    app : M " " N [assoc=left] => App(M, N)\n'
        '    pair : M ", " N [assoc=right] => Pair(M, N)\n',
        "associate differently",
        "    app = pair\n",
    )


def test_a_relation_to_an_unknown_production_is_refused() -> None:
    _refused(LAM, "names no production", "    lam > nope\n")


def test_a_quotation_with_two_readings_is_refused_naming_both() -> None:
    program, _ = _table(
        '    a : M " + " N [assoc=left] => App(M, N)\n'
        '    b : M " + " N " + " P => App(App(M, N), Fst(P))\n'
    )
    with pytest.raises(QiecDiagnosticError, match="reads two ways") as caught:
        quote(program, ("N",), "x, y, z ⊢ x + y + z")
    message = str(caught.value)
    assert "production `a`" in message and "production `b`" in message


def test_a_quotation_that_does_not_read_is_refused_at_the_token() -> None:
    program, _ = _table(LAM)
    with pytest.raises(QiecDiagnosticError, match="at `.`") as caught:
        quote(program, ("N",), "λx. x . x")
    assert caught.value.column == 21
    with pytest.raises(QiecDiagnosticError, match="at end of the quotation"):
        quote(program, ("N",), "λx.")
