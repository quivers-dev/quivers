"""Code quotations build the meta phase's quoted syntax.

A quotation annotated with ``SynValue``, ``SynType``, or ``SynComp`` quotes
QVR and elaborates to the constructor tree of that quoted-syntax family, the
representation the meta phase splices; antiquotations stand for values of
the family their position takes. A generator written with code quotations
splices the same declaration as one written with constructor trees.
"""

from __future__ import annotations

import pytest

from quivers.dsl import parse
from quivers.dsl.ast_nodes import Module
from quivers.dsl.emit import module_to_source
from quivers.dsl.meta import expand_meta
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


MULTI_LINE = """
meta define gen(name : String, offset : SynValue) : SynDecl !{} =
    return ([|
        define $name(x : Int) : Int !{} =
            let y = x + $offset
            if y > 10 then
                return y
            else
                return 0
    |] : SynDecl)

$gen("shifted", ([| 7 |] : SynValue))
"""

HAND_WRITTEN = """define shifted(x : Int) : Int !{} =
    let y = x + 7
    if y > 10 then
        return y
    else
        return 0
"""


@pytest.mark.parametrize(("n", "expected"), [(5, 12), (1, 0), (4, 11)])
def test_a_multi_line_declaration_quotation_is_spliced(n: int, expected: int) -> None:
    assert int(run(compile_source(MULTI_LINE), "shifted", n)) == expected


def test_the_spliced_declaration_round_trips_to_its_quoted_text() -> None:
    expansion = expand_meta(parse(MULTI_LINE), module_name="m", file_path="m.qvr")
    (spliced_decl,) = [
        s for s in expansion.module.statements if getattr(s, "name", "") == "shifted"
    ]
    spliced = module_to_source(Module(statements=(spliced_decl,)))
    assert spliced == module_to_source(parse(HAND_WRITTEN))


def test_a_quoted_family_and_a_quoted_match_are_spliced() -> None:
    source = """
meta define gen() : Seq[SynDecl] !{} =
    let family = ([|
        family Shape : Type
            constructor Dot : Shape
            constructor Box : Int -> Shape
    |] : SynDecl)
    let area = ([|
        define area(s : Shape) : Int !{} =
            case s
                Dot =>
                    return 0
                Box(w) =>
                    return w * w
    |] : SynDecl)
    return SeqCons(family, SeqCons(area, SeqNil))

$gen()

define probe(w : Int) : Int !{} =
    let a <- area(Box(w))
    return a
"""
    assert int(run(compile_source(source), "probe", 6)) == 36


def test_a_multi_line_quotation_must_start_after_its_bracket() -> None:
    source = """
meta define bad() : SynDecl !{} =
    return ([| define f() : Int !{} =
            return 1
    |] : SynDecl)

static assert true
"""
    with pytest.raises(QiecDiagnosticError, match="starts on the line after"):
        compile_source(source)


STRUCTURAL_FORMS = """
meta define gen() : Seq[SynDecl] !{} =
    let pair = ([| {a : Int, b : Int} |] : SynType)
    let choice = ([| <one : Int, none> |] : SynType)
    let int = ([| Int |] : SynType)
    let swap = CompReturn(([| {a = r.b, b = r.a} |] : SynValue))
    let widen = CompReturn(([| {(r \\ a) with a = 7} |] : SynValue))
    let picked = CompReturn(([| (<one = n> : <one : Int, none>) |] : SynValue))
    let skipped = CompReturn(([| <none> |] : SynValue))
    let pure_row = RowClosed(SeqNil)
    let record = SeqCons(Param("r", pair), SeqNil)
    return SeqCons(DeclComputation("swap", SeqNil, record, pair, pure_row, swap), SeqCons(DeclComputation("widen", SeqNil, record, pair, pure_row, widen), SeqCons(DeclComputation("pick", SeqNil, SeqCons(Param("n", int), SeqNil), choice, pure_row, picked), SeqCons(DeclComputation("skip", SeqNil, SeqNil, choice, pure_row, skipped), SeqNil))))

$gen()

define swapped() : Int !{} =
    let r <- swap({a = 1, b = 2})
    return 10 * r.a + r.b

define widened() : Int !{} =
    let r <- widen({a = 1, b = 2})
    return 10 * r.a + r.b

define read(c : <one : Int, none>) : Int !{} =
    case c
        one(n) =>
            return n
        none =>
            return 0 - 1

define chosen() : Int !{} =
    let c <- pick(4)
    let n <- read(c)
    return n

define passed() : Int !{} =
    let c <- skip()
    let n <- read(c)
    return n
"""


@pytest.mark.parametrize(
    ("entry", "expected"),
    [("swapped", 21), ("widened", 72), ("chosen", 4), ("passed", -1)],
)
def test_records_extensions_injections_and_ascriptions_are_quoted(
    entry: str, expected: int
) -> None:
    assert int(run(compile_source(STRUCTURAL_FORMS), entry)) == expected


SUM_CASE = """
meta define gen() : Seq[SynDecl] !{} =
    let int = ([| Int |] : SynType)
    let sum = ([| Int + Int |] : SynType)
    let body = ([|
        case e
            inj[0](n) =>
                return n
            inj[1](m) =>
                return 0 - m
    |] : SynComp)
    return SeqCons(DeclComputation("signed", SeqNil, SeqCons(Param("e", sum), SeqNil), int, RowClosed(SeqNil), body), SeqNil)

$gen()

define second() : Int !{} =
    let n <- signed(inj[1](5))
    return n
"""


def test_a_quoted_injection_pattern_keeps_its_position() -> None:
    assert int(run(compile_source(SUM_CASE), "second")) == -5
