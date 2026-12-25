"""Implicit module parameters and their coherent, tabled resolution.

A ``{module M : S}`` parameter is filled by the implicit module in scope
that solves the requirement: the signature with its sharing constraints at
the call's static arguments. Two solutions are an error, never a choice;
no solution names the requirement; a recursive instance resolves through
its own parameters; and a goal met again while it is solved has no
solution along that path, so resolution terminates.
"""

from __future__ import annotations

import pytest

from quivers.dsl import loads
from quivers.dsl.modules import ModuleError
from quivers.qiec import invoke_entry

EQ = """\
signature Eq
    family T : Type
    define eq(x : T, y : T) : Bool !{}

family Box[A : Type] : Type
    constructor Wrap : A -> Box[A]

implicit module IntEq : Eq with family T = Int
    export family T : Type = Int
    export define eq(x : Int, y : Int) : Bool !{} =
        return x == y

define same[A : Type]({module E : Eq with family T = A}, x : A, y : A) : Bool !{} =
    E.eq(x, y)
"""

BOX_EQ = """
implicit module BoxEq(E : Eq) : Eq with family T = Box[E.T]
    export family T : Type = Box[E.T]
    export define eq(x : Box[E.T], y : Box[E.T]) : Bool !{} =
        case x motive => Bool
            Wrap(a) =>
                case y motive => Bool
                    Wrap(b) =>
                        E.eq(a, b)
"""


def _truth(program, name: str, *arguments: int) -> bool:
    return bool(invoke_entry(program.qiec, name, arguments).value)


def test_an_implicit_parameter_resolves_to_the_instance_in_scope() -> None:
    program = loads(
        EQ
        + """
define main(n : Int) : Bool !{} =
    same[Int](n, 3)
"""
    )
    assert _truth(program, "main", 3) is True
    assert _truth(program, "main", 4) is False


def test_a_recursive_instance_resolves_through_its_parameter() -> None:
    program = loads(
        EQ
        + BOX_EQ
        + """
define main(n : Int) : Bool !{} =
    let a = (Wrap((Wrap(n) : Box[Int])) : Box[Box[Int]])
    let b = (Wrap((Wrap(3) : Box[Int])) : Box[Box[Int]])
    same[Box[Box[Int]]](a, b)
"""
    )
    assert _truth(program, "main", 3) is True
    assert _truth(program, "main", 5) is False


def test_resolution_terminates_on_an_instance_that_requires_itself() -> None:
    program = loads(
        EQ
        + """
implicit module Again(E : Eq) : Eq with family T = E.T
    export family T : Type = E.T
    export define eq(x : E.T, y : E.T) : Bool !{} =
        E.eq(x, y)

define main(n : Int) : Bool !{} =
    same[Int](n, 3)
"""
    )
    assert _truth(program, "main", 3) is True


def test_two_solutions_are_refused_with_both_named() -> None:
    with pytest.raises(ModuleError) as caught:
        loads(
            EQ
            + """
implicit module ModEq : Eq with family T = Int
    export family T : Type = Int
    export define eq(x : Int, y : Int) : Bool !{} =
        return x - y == 0

define main(n : Int) : Bool !{} =
    same[Int](n, 3)
"""
        )
    assert caught.value.code == "implicit-ambiguous"
    message = str(caught.value)
    assert "both IntEq and ModEq match it" in message
    assert "Eq with family T = Int" in message


def test_a_missing_instance_names_the_requirement() -> None:
    with pytest.raises(ModuleError) as caught:
        loads(
            EQ
            + """
define main(x : Real) : Bool !{} =
    same[Real](x, 3.0)
"""
        )
    assert caught.value.code == "implicit-missing"
    assert "the requirement Eq with family T = Real" in str(caught.value)


def test_instances_are_scoped_by_import() -> None:
    library = (
        EQ.replace("define same", "export define same")
        .replace("implicit module IntEq", "export implicit module IntEq")
        .replace("signature Eq", "export signature Eq")
        .replace("family Box", "export family Box")
    )
    program = loads(
        """\
import eqs as Q

define main(n : Int) : Bool !{} =
    Q.same[Int](n, 3)
""",
        modules={"eqs": library},
    )
    assert _truth(program, "main", 3) is True
    hidden = library.replace("export implicit module IntEq", "implicit module IntEq")
    with pytest.raises(ModuleError) as caught:
        loads(
            """\
import eqs as Q

define main(n : Int) : Bool !{} =
    Q.same[Int](n, 3)
""",
            modules={"eqs": hidden},
        )
    assert caught.value.code == "implicit-missing"


def test_a_static_argument_must_agree_with_the_resolved_module() -> None:
    program = loads(
        EQ
        + """
define main(n : Int) : Bool !{} =
    same[Int](n, n)
"""
    )
    assert _truth(program, "main", 7) is True


def test_static_arguments_are_inferred_from_the_arguments() -> None:
    program = loads(
        EQ
        + BOX_EQ
        + """
define main(n : Int) : Bool !{} =
    let a = (Wrap(n) : Box[Int])
    let b = (Wrap(3) : Box[Int])
    let flat <- same(n, 3)
    let boxed <- same(a, b)
    return flat && boxed
"""
    )
    assert _truth(program, "main", 3) is True
    assert _truth(program, "main", 4) is False


def test_a_static_argument_the_arguments_leave_open_is_named() -> None:
    with pytest.raises(ModuleError) as caught:
        loads(
            EQ
            + """
define pick[A : Type]({module E : Eq with family T = A}, n : Int) : Int !{} =
    return n

define main(n : Int) : Int !{} =
    pick(n)
"""
        )
    assert caught.value.code == "implicit-missing"
    message = str(caught.value)
    assert "static argument(s) A" in message
    assert "are not determined by the call's arguments" in message
