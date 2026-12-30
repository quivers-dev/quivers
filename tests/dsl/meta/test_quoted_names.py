"""Quoted names resolve in the scope of the module that wrote them.

A generator in an imported module builds a declaration whose quoted names,
``"Line"`` and ``"Shape"``, are spelled as that module spells them. Spliced
into the root, they mean the imported module's declarations, so the root's
own ``Shape`` does not capture them, a qualified name the module imports
resolves through its import, and a name the module does not bind is left to
the splice site. A name may also reach its position as the argument of a
helper whose parameter carries it there, in which case it is resolved where
the argument is written.
"""

from __future__ import annotations

import pytest

from quivers.dsl import loads, parse
from quivers.dsl.modules import ModuleError, NameParameters

from tests.dsl.meta._support import as_int, plain

LIB = """import base

export family Shape : Type
    constructor Dot : Shape
    constructor Line : Int -> Shape

export meta define make() : Seq[SynDecl] !{} =
    let body = CompReturn(ValueCall("Line", SeqCons(ValueInt(3), SeqNil)))
    return SeqCons(DeclComputation("origin", SeqNil, SeqNil, TypeName("Shape"), RowClosed(SeqNil), body), SeqNil)

export meta define make_point() : Seq[SynDecl] !{} =
    let body = CompReturn(ValueCall("base.Point", SeqCons(ValueInt(7), SeqNil)))
    return SeqCons(DeclComputation("point", SeqNil, SeqNil, TypeName("base.Pt"), RowClosed(SeqNil), body), SeqNil)

export meta define make_free() : Seq[SynDecl] !{} =
    let body = CompCall("helper", SeqNil, SeqNil)
    return SeqCons(DeclComputation("free", SeqNil, SeqNil, TypeName("Int"), RowClosed(SeqNil), body), SeqNil)
"""

BASE = """export family Pt : Type
    constructor Point : Int -> Pt
"""

BROKEN = """import base

export meta define make_unknown() : Seq[SynDecl] !{} =
    let body = CompReturn(ValueCall("base.Nowhere", SeqNil))
    return SeqCons(DeclComputation("lost", SeqNil, SeqNil, TypeName("Int"), RowClosed(SeqNil), body), SeqNil)
"""

RELAY = """export family Shape : Type
    constructor Dot : Shape
    constructor Line : Int -> Shape

export meta define wrap(image : String) : SynValue !{} =
    return ValueCall(image, SeqCons(ValueInt(3), SeqNil))

export meta define relay(image : String) : SynValue !{} =
    let alias = image
    wrap(alias)

export meta define label(text : String) : SynValue !{} =
    return ValueString(text)

export meta define returning(name : String, result : String, value : SynValue) : Seq[SynDecl] !{} =
    return SeqCons(DeclComputation(name, SeqNil, SeqNil, TypeName(result), RowClosed(SeqNil), CompReturn(value)), SeqNil)

export meta define make_wrapped() : Seq[SynDecl] !{} =
    let v <- wrap("Line")
    returning("wrapped", "Shape", v)

export meta define make_relayed() : Seq[SynDecl] !{} =
    let target = "Line"
    let v <- relay(target)
    returning("relayed", "Shape", v)

export meta define make_inner() : Seq[SynDecl] !{} =
    let v <- around("Line")
    returning("inner", "Shape", v)
where
    define around(callee : String) : SynValue !{} =
        wrap(callee)

export meta define make_label() : Seq[SynDecl] !{} =
    let v <- label("Line")
    returning("text", "String", v)
"""

USER = """import relay

export family Mark : Type
    constructor Tick : Int -> Mark

export meta define make_ticked() : Seq[SynDecl] !{} =
    let v <- relay.wrap("Tick")
    relay.returning("ticked", "Mark", v)
"""

MODULES = {"lib": LIB, "base": BASE, "broken": BROKEN, "relay": RELAY, "user": USER}


def test_bare_names_of_an_imported_template_mean_its_module_declarations() -> None:
    root = """import lib

family Shape : Type
    constructor Line : Int -> Shape

$lib.make()

define size() : Int !{} =
    let s <- origin()
    case s
        lib.Line(n) =>
            return n
        lib.Dot =>
            return 0
"""
    program = loads(root, modules=MODULES)
    assert as_int(program.run("size").value) == 3


def test_a_reflected_pattern_synonym_resolves_constructors_where_written() -> None:
    library = """export family Remote : Type
    constructor Box : Int -> Remote

export meta define make() : SynDecl !{} =
    let body = PatternConstructor("Box", SeqNil, SeqCons(PatternName("x"), SeqNil))
    return DeclPattern("RemoteBox", SeqNil, SeqCons("x", SeqNil), body)
"""
    root = """import lib

family Local : Type
    constructor Box : String -> Local

$lib.make()

define probe() : Int !{} =
    let item = (RemoteBox(42) : lib.Remote)
    case item
        RemoteBox(n) =>
            return n
"""
    program = loads(root, modules={"lib": library})
    assert as_int(program.run("probe").value) == 42


def test_a_qualified_name_resolves_through_the_writing_module_import() -> None:
    root = """import lib
import base

$lib.make_point()

define seven() : Int !{} =
    let p <- point()
    case p
        base.Point(n) =>
            return n
"""
    program = loads(root, modules=MODULES)
    assert as_int(program.run("seven").value) == 7


def test_a_name_the_writing_module_does_not_bind_is_left_to_the_splice_site() -> None:
    root = """import lib

define helper() : Int !{} =
    return 11

$lib.make_free()
"""
    program = loads(root, modules=MODULES)
    assert as_int(program.run("free").value) == 11


def test_a_missing_member_of_an_import_is_refused_where_it_is_quoted() -> None:
    root = "import broken\n\n$broken.make_unknown()\n"
    with pytest.raises(ModuleError, match="broken:4:.*exports no 'Nowhere'"):
        loads(root, modules=MODULES)


@pytest.mark.parametrize("generated", ["wrapped", "relayed", "inner"])
def test_a_name_passed_to_a_helper_resolves_where_it_is_written(
    generated: str,
) -> None:
    root = f"""import relay

family Shape : Type
    constructor Line : Int -> Shape

$relay.make_{generated}()

define size() : Int !{{}} =
    let s <- {generated}()
    case s
        relay.Line(n) =>
            return n
        relay.Dot =>
            return 0
"""
    program = loads(root, modules=MODULES)
    assert as_int(program.run("size").value) == 3


def test_a_name_passed_to_an_imported_helper_resolves_in_the_caller() -> None:
    root = """import user

$user.make_ticked()

define count() : Int !{} =
    let m <- ticked()
    case m
        user.Tick(n) =>
            return n
"""
    program = loads(root, modules=MODULES)
    assert as_int(program.run("count").value) == 3


def test_a_string_that_reaches_no_name_position_is_left_as_written() -> None:
    root = "import relay\n\n$relay.make_label()\n"
    program = loads(root, modules=MODULES)
    assert plain(program.run("text").value) == "Line"


FLOWS = """meta define direct(a : String, b : String) : SynValue !{} =
    return ValueCall(a, SeqCons(ValueString(b), SeqNil))

meta define relayed(x : String) : SynValue !{} =
    let y = x
    direct(y, "text")

meta define forward(x : String) : SynValue !{} =
    finish(x)

meta define finish(z : String) : SynValue !{} =
    return ValueConstruct(z, SeqNil)

meta define shadowed(x : String) : SynValue !{} =
    let x = "fixed"
    return ValueCall(x, SeqNil)

meta define cased(x : String, s : Seq[String]) : SynValue !{} =
    case s
        SeqCons(x, rest) =>
            return ValueCall(x, SeqNil)
        SeqNil =>
            return ValueString(x)

meta define captured(image : String, label : String, hidden : String) : SynValue !{} =
    inner(label)
where
    define inner(hidden : String) : SynValue !{} =
        let constructor = image
        direct(constructor, hidden)

meta define outer(p : String, q : String) : SynValue !{} =
    inner(q)
where
    define inner(r : String) : SynValue !{} =
        return ValueCall(r, SeqNil)
"""


def test_name_parameters_follow_values_into_quoted_name_positions() -> None:
    names = NameParameters().learn(parse(FLOWS).statements)
    carried = {name: entry.names for name, entry in names.computations.items()}
    assert carried == {
        "direct": (0,),
        "relayed": (0,),
        "forward": (0,),
        "finish": (0,),
        "shadowed": (),
        "cased": (),
        "outer": (1,),
        "captured": (0,),
    }
    assert names.local_computations["outer"]["inner"].names == (0,)
    assert names.local_computations["captured"]["inner"].names == ()
