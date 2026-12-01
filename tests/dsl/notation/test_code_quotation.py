"""Code quotations build the meta phase's quoted syntax.

A quotation annotated with ``SynValue``, ``SynType``, or ``SynComp`` quotes
QVR and elaborates to the constructor tree of that quoted-syntax family, the
representation the meta phase splices; antiquotations stand for values of
the family their position takes. A generator written with code quotations
splices the same declaration as one written with constructor trees.
"""

from __future__ import annotations

import pytest

from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from tests.dsl.meta._support import compile_source, run

QUOTED = """
meta define double_body(x : SynValue) : SynComp !{} =
    return ([| return $x * 2 |] : SynComp)

meta define gen() : Seq[SynDecl] !{} =
    let body <- double_body(([| n + 1 |] : SynValue))
    let ty = ([| Int |] : SynType)
    return SeqCons(DeclComputation("double", SeqNil, SeqCons(Param("n", ty), SeqNil), ty, RowClosed(SeqNil), body), SeqNil)

$gen()
"""

BY_HAND = """
meta define gen() : Seq[SynDecl] !{} =
    let sum = ValueBinary("+", ValueVar("n"), ValueInt(1))
    let body = CompReturn(ValueBinary("*", sum, ValueInt(2)))
    let ty = TypeName("Int")
    return SeqCons(DeclComputation("double", SeqNil, SeqCons(Param("n", ty), SeqNil), ty, RowClosed(SeqNil), body), SeqNil)

$gen()
"""


@pytest.mark.parametrize("n", [0, 3, -5])
def test_a_quoted_generator_splices_what_the_hand_written_one_does(n: int) -> None:
    quoted = compile_source(QUOTED)
    by_hand = compile_source(BY_HAND)
    assert (
        int(run(quoted, "double", n)) == int(run(by_hand, "double", n)) == (n + 1) * 2
    )


def test_a_quoted_call_names_its_callee_with_a_string_splice() -> None:
    source = """
define inc(n : Int) : Int !{} =
    return n + 1

meta define gen(callee : String) : Seq[SynDecl] !{} =
    let ty = ([| Int |] : SynType)
    let body = ([| $callee(m) |] : SynComp)
    return SeqCons(DeclComputation("apply", SeqNil, SeqCons(Param("m", ty), SeqNil), ty, RowClosed(SeqNil), body), SeqNil)

$gen("inc")
"""
    assert int(run(compile_source(source), "apply", 41)) == 42


def test_an_antiquotation_of_the_wrong_category_is_refused() -> None:
    source = """
meta define bad(n : Int) : SynValue !{} =
    return ([| $n + 1 |] : SynValue)

static assert true
"""
    with pytest.raises(
        QiecDiagnosticError, match="has type Int, expected SynValue"
    ) as caught:
        compile_source(source)
    assert caught.value.line == 3


def test_a_form_the_quoted_syntax_does_not_represent_is_refused() -> None:
    source = """
meta define bad() : SynValue !{} =
    return ([| f(x=1) |] : SynValue)

static assert true
"""
    with pytest.raises(QiecDiagnosticError, match="named arguments"):
        compile_source(source)
