"""Every object with values has one element type, read from its shape.

The element type types a program's input at the object and is compared
with what a program returns there, so it is one function of the object:
the declared type, the coordinates, the type of an enumerated object's
symbols, or the positions of a set given by its size.
"""

from __future__ import annotations

import pytest

from quivers.dsl import loads, parse
from quivers.dsl.ast_nodes import ProgramDecl
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import _Elaborator, kept_or_prepared_source
from quivers.qiec.types import render_static

_OBJECTS = """\
index Tense = Past | Future

family Voice : Type
    constructor Active : Voice
    constructor Passive : Voice

object Sized : FinSet 3
object Open : FinSet _
object Named : {a, b, c}
object Again : Named
object Other : {d, e, f}
object Copy : Sized
object Line : Real 1
object Plane : Real 2
object Wave : Complex 2
object Tenses : Tense
object Voices : Voice
object Flags : Bool
object Counts : Int
object Pairs : Sized * Named

program p(x : Real) : Line -> Line
    return x
"""


def _elaborator(source: str) -> tuple[_Elaborator, ProgramDecl]:
    """The elaborator of a source, after elaboration, and its last program."""
    module = parse(source)
    elaborator = _Elaborator(
        kept_or_prepared_source(module, module_name="objects", file_path="objects.qvr")
    )
    elaborator.elaborate()
    programs = [item for item in module.statements if isinstance(item, ProgramDecl)]
    return elaborator, programs[-1]


@pytest.mark.parametrize(
    ("name", "element"),
    [
        ("Sized", "Fin 3"),
        ("Open", "Fin Open"),
        ("Copy", "Fin 3"),
        ("Named", "Named"),
        ("Again", "Named"),
        ("Other", "Other"),
        ("Tenses", "Tense"),
        ("Voices", "Voice"),
        ("Flags", "Bool"),
        ("Counts", "Int"),
        ("Line", "Real[Fin 1]"),
        ("Plane", "Real[Fin 2]"),
        ("Wave", "Complex[Fin 2]"),
        ("Pairs", "Product2[Fin 3, Named]"),
    ],
)
def test_an_object_has_the_element_type_of_its_declaration(
    name: str, element: str
) -> None:
    elaborator, program = _elaborator(_OBJECTS)
    found = elaborator._object_element(elaborator._program_objects[name], program)
    assert found is not None
    assert render_static(found) == element


def test_an_index_sort_and_an_enumeration_of_one_size_differ() -> None:
    """The element type is the declaration's own, not one per cardinality."""
    elaborator, program = _elaborator(_OBJECTS)
    named, other, sized = (
        elaborator._object_element(elaborator._program_objects[name], program)
        for name in ("Named", "Other", "Sized")
    )
    assert len({named, other, sized}) == 3


def test_a_refusal_names_the_enumerated_type_of_a_codomain() -> None:
    """Positions of `Fin 3` are no elements of a set of four symbols."""
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(
            "object In : Real 1\n"
            "object Classes : FinSet 3\n"
            "object Out : {a, b, c, d}\n\n"
            "morphism draw : In -> Classes ~ Categorical(probs=[0.2, 0.3, 0.5])\n\n"
            "program p : In -> Out\n"
            "    let z <- sample draw\n"
            "    return z\n\n"
            "export p\n"
        )
    assert raised.value.message == (
        "program 'p' returns 'z' of type Fin 3, whose elements are the 3 values of "
        "Fin 3, at its codomain `Out` (`Out`), a finite set of 4 elements"
    )
