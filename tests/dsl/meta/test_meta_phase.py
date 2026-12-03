"""The meta phase: static assertions, splices, phase separation, provenance."""

from __future__ import annotations

import pytest

from quivers.cli.check import check_file
from quivers.dsl import parse
from quivers.dsl.emit import module_to_source
from quivers.dsl.meta import expand_meta, meta_library, provenance_digest
from quivers.dsl.meta.library import LIBRARY_DIRECTORY, LIBRARY_FILES
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.content_hash import CoreJson, tagged_digest

from tests.dsl.meta._support import as_int, compile_source, run

SQUARE = """meta define square(x : Int) : Int !{} =
    return x * x
"""


def _expand(source: str):
    return expand_meta(parse(source), module_name="test", file_path="test.qvr")


def test_a_true_static_assertion_checks() -> None:
    expansion = _expand(SQUARE + "\nstatic assert square(3) == 9\n")
    (assertion,) = expansion.assertions
    assert assertion.holds
    assert assertion.source == "square(3) == 9"
    assert (assertion.line, assertion.col) == (4, 0)


def test_a_false_static_assertion_names_its_location_and_values() -> None:
    source = SQUARE + "\n\nstatic assert square(3) == 10\n"
    with pytest.raises(QiecDiagnosticError) as raised:
        compile_source(source)
    error = raised.value
    assert error.code == "qiec-static-assert"
    assert (error.line, error.column) == (5, 0)
    assert "square(3) == 10 evaluated to false" in error.message
    assert "left side 9" in error.message
    assert "right side 10" in error.message


def test_a_static_assertion_must_be_boolean() -> None:
    with pytest.raises(QiecDiagnosticError) as raised:
        compile_source(SQUARE + "\nstatic assert square(3)\n")
    assert raised.value.line == 4


def test_static_assertions_read_finite_families() -> None:
    source = """family Color : Type
    constructor Red : Color
    constructor Green : Color

meta define is_red(c : Color) : Bool !{} =
    case c
        Red =>
            return true
        Green =>
            return false

static assert is_red(Red)
"""
    assert _expand(source).assertions[0].holds
    with pytest.raises(
        QiecDiagnosticError, match="is_red\\(Green\\) evaluated to false"
    ):
        compile_source(source.replace("is_red(Red)", "is_red(Green)"))


def test_run_time_code_cannot_call_a_meta_definition() -> None:
    source = (
        SQUARE
        + """
define uses(x : Int) : Int !{} =
    let y <- square(x)
    return y
"""
    )
    with pytest.raises(QiecDiagnosticError) as raised:
        compile_source(source)
    error = raised.value
    assert error.code == "qiec-phase"
    assert "'square' is a meta declaration (line 1)" in error.message
    assert error.line == 5


def test_run_time_code_cannot_name_a_meta_family() -> None:
    source = """meta family Tag : Type
    constructor Tagged : Tag

define uses(t : Tag) : Int !{} =
    return 0
"""
    with pytest.raises(QiecDiagnosticError) as raised:
        compile_source(source)
    assert raised.value.code == "qiec-phase"
    assert "'Tag' is a meta declaration" in raised.value.message


GENERATOR = """meta define constant(name : String, value : Int) : SynDecl !{} =
    return DeclComputation(name, SeqNil, SeqNil, TypeName("Int"), RowClosed(SeqNil), CompReturn(ValueInt(value)))

$constant("answer", square(6) + 6)

define uses : Int !{} =
    let x <- answer()
    return x
"""


def test_a_splice_generates_a_checked_declaration() -> None:
    module = compile_source(SQUARE + "\n" + GENERATOR)
    assert as_int(run(module, "uses")) == 42
    assert all(item.name != "square" for item in module.computations)


def test_quoted_index_sort_keeps_constructor_argument_sorts() -> None:
    source = """meta define declare(declaration : SynDecl) : SynDecl !{} =
    return declaration

$declare(([| index Depth = Root | Step(Depth) | Pair(Depth, Depth) |] : SynDecl))

family Witness(d : Depth) : Type
    constructor Reached : Witness(Pair(Step(Root), Root))

define probe() : Int !{} =
    let witness = (Reached : Witness(Pair(Step(Root), Root)))
    case witness
        Reached =>
            return 42
"""
    assert as_int(run(compile_source(source), "probe")) == 42


def test_quoted_pattern_synonyms_support_construction_and_matching() -> None:
    source = """family Item : Type
    constructor Zero : Item
    constructor Box : Int * Item -> Item

meta define declare() : Seq[SynDecl] !{} =
    let zero = ([| pattern V0() = Zero |] : SynDecl)
    let boxed = ([| pattern V1(x) = Box(x, Zero) |] : SynDecl)
    return SeqCons(zero, SeqCons(boxed, SeqNil))

$declare()

define unbox(item : Item) : Int !{} =
    case item
        V0 =>
            return 0
        V1(x) =>
            return x
        _ =>
            return -1

define probe() : Int !{} =
    let zero <- unbox(V0())
    let answer <- unbox(V1(42))
    return zero + answer
"""
    assert as_int(run(compile_source(source), "probe")) == 42


def test_quoted_pattern_synonym_preserves_static_binders() -> None:
    source = """meta define declare() : SynDecl !{} =
    return ([| pattern CellAt[m](value) = Cell[m](value) |] : SynDecl)

$declare()
"""
    expansion = _expand(source)
    (alias,) = expansion.generated
    expected = parse("pattern CellAt[m](value) = Cell[m](value)\n")
    assert alias.name == "CellAt"
    assert module_to_source(expansion.module) == module_to_source(expected)


def test_an_ill_typed_generated_declaration_names_generator_and_splice() -> None:
    source = """meta define broken(name : String) : SynDecl !{} =
    return DeclComputation(name, SeqNil, SeqNil, TypeName("Int"), RowClosed(SeqNil), CompReturn(ValueString("no")))

$broken("bad")
"""
    with pytest.raises(QiecDiagnosticError) as raised:
        compile_source(source)
    error = raised.value
    assert (error.line, error.column) == (4, 0)
    assert "generated by broken at line 1, col 0" in error.message
    assert "spliced at line 4, col 0" in error.message
    assert "bad" in error.message


def test_a_splice_needs_a_meta_generator_of_declarations() -> None:
    with pytest.raises(QiecDiagnosticError) as raised:
        compile_source(SQUARE + "\n$square(2)\n")
    assert raised.value.code == "qiec-splice"
    assert "returns Int" in raised.value.message
    source = """define plain(x : Int) : Int !{} =
    return x

$plain(1)
"""
    with pytest.raises(QiecDiagnosticError) as raised:
        compile_source(source)
    assert "'plain' is a run-time computation" in raised.value.message


def test_a_refusing_generator_fails_at_the_splice() -> None:
    source = """meta define never(name : String) : SynDecl !{refusal} =
    let refused <- refuse[SynDecl]("nothing to generate for " + name)
    return refused

$never("x")
"""
    with pytest.raises(QiecDiagnosticError) as raised:
        compile_source(source)
    assert raised.value.code == "qiec-splice"
    assert raised.value.line == 5
    assert "nothing to generate for x" in raised.value.message


def test_a_module_cannot_reuse_a_meta_library_name() -> None:
    source = """meta family Seq : Type
    constructor Only : Seq
"""
    with pytest.raises(QiecDiagnosticError) as raised:
        compile_source(source)
    assert raised.value.code == "qiec-meta-name"
    assert "'Seq' is declared by the meta-phase library" in raised.value.message


def _digest(source: str) -> str:
    (generated,) = _expand(source).generated
    return generated.provenance.digest


def test_meta_inputs_enter_the_hash_of_generated_declarations() -> None:
    base = SQUARE + "\n" + GENERATOR
    reference = _digest(base)
    assert _digest(base) == reference
    moved = "\n\n# a comment\n" + base.replace("\n\n$constant", "\n\n\n$constant")
    assert _digest(moved) == reference
    assert _digest(base.replace("square(6) + 6", "square(6) + 7")) != reference
    assert _digest(base.replace("return x * x", "return x * x + 0")) != reference
    unrelated = base + "\nmeta define unused(x : Int) : Int !{} =\n    return x\n"
    assert _digest(unrelated) == reference
    assert _digest(base.replace("ValueInt(value)", "ValueInt(value + 0)")) != reference


def test_meta_surface_round_trips_through_the_emitter() -> None:
    source = """family Term : Type deriving (Eq, Quote[Term via q])
    constructor Leaf : Int -> Term

meta define q : Morph !{} =
    return Morph(SeqNil)

static assert 1 + 1 == 2

$gen[Int](1, "x")

deriving (Show) for Term
"""
    emitted = module_to_source(parse(source))
    assert "family Term : Type deriving (Eq, Quote[Term via q])" in emitted
    assert "meta define q() : Morph !{} =" in emitted
    assert "static assert 1 + 1 == 2" in emitted
    assert '$gen[Int](1, "x")' in emitted
    assert "deriving (Show) for Term" in emitted
    assert module_to_source(parse(emitted)) == emitted


def test_qvr_check_reports_a_false_assertion_with_its_code(tmp_path) -> None:
    path = tmp_path / "assertions.qvr"
    path.write_text(SQUARE + "\nstatic assert square(3) == 10\n")
    (diagnostic,) = check_file(path)
    assert (diagnostic.line, diagnostic.col) == (4, 0)
    assert diagnostic.code == "qiec-static-assert"
    assert "left side 9" in diagnostic.message
    path.write_text(SQUARE + "\nstatic assert square(3) == 9\n")
    assert check_file(path) == []


def test_provenance_digests_are_tagged_content_digests() -> None:
    parts = {
        "library": "l",
        "closure": ["c"],
        "inputs": ["i"],
        "declaration": "d",
    }
    expected = tagged_digest("meta-provenance", parts)
    assert (
        provenance_digest(library="l", closure=("c",), inputs=("i",), declaration="d")
        == expected
    )
    assert (
        provenance_digest(library="l", closure=("c",), inputs=("j",), declaration="d")
        != expected
    )
    library = meta_library()
    sources: dict[str, CoreJson] = {
        name: (LIBRARY_DIRECTORY / name).read_text() for name in LIBRARY_FILES
    }
    assert library.digest == tagged_digest("meta-library", sources)
