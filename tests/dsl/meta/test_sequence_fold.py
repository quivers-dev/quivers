"""The fold of the meta prelude's sequences.

``Seq`` derives ``Fold`` in the library, so a meta computation folds a
sequence as it folds a family of its own, and a clause of a module that
derives for ``Seq`` is refused with the reason.
"""

from __future__ import annotations

import pytest

from quivers.dsl import loads
from quivers.dsl.meta.library import LIBRARY_DIRECTORY
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.source_files import source_overrides

NAMES = """meta define finish(nothing : Unit) : Seq[String] !{} =
    return SeqNil

meta define step(fields : String * Seq[String]) : Seq[String] !{} =
    return SeqCons("Slot" + fields[0], fields[1])

meta define slots(xs : Seq[String]) : Seq[String] !{} =
    Seq.fold[String, Seq[String]](finish, step, xs)

meta define inferred(xs : Seq[String]) : Seq[String] !{} =
    Seq.fold(finish, step, xs)

meta define joined(xs : Seq[String]) : String !{} =
    Seq.fold[String, String](empty, append, xs)
where
    define empty(nothing : Unit) : String !{} =
        return "."
    define append(fields : String * String) : String !{} =
        return fields[0] + fields[1]

meta define holds(xs : Seq[String], expected : String) : Bool !{} =
    let text <- joined(xs)
    return text == expected

meta define both_hold() : Bool !{} =
    let names = SeqCons("Wh", SeqCons("Np", SeqNil))
    let written <- slots(names)
    let read <- inferred(names)
    let first <- holds(written, "SlotWhSlotNp.")
    let second <- holds(read, "SlotWhSlotNp.")
    return first && second

"""


def test_a_meta_computation_folds_a_sequence_in_order() -> None:
    loads(NAMES + "static assert both_hold()\n")


def test_a_false_assertion_about_the_fold_fails() -> None:
    """Control: the assertion above is evaluated, and the order of the
    elements decides it."""
    source = NAMES.replace(
        "return fields[0] + fields[1]", "return fields[1] + fields[0]"
    )
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source + "static assert both_hold()\n")
    assert raised.value.code == "qiec-static-assert"


def test_a_module_does_not_derive_for_a_library_family() -> None:
    with pytest.raises(QiecDiagnosticError) as raised:
        loads("deriving (Fold) for Seq\n")
    assert raised.value.code == "qiec-deriving"
    assert "Seq is a family of the meta-phase library" in str(raised.value)


def test_a_handler_that_folds_a_sequence_to_derive_the_fold_is_refused() -> None:
    """The library with ``Fold`` reading the group's names through ``Seq.fold``,
    whose instance ``Fold`` itself generates."""
    path = LIBRARY_DIRECTORY / "deriving.qvr"
    text = path.read_text(encoding="utf-8")
    start = text.index("define desc_names(")
    end = text.index("#! The families of the list that reach its first", start)
    folded = """define desc_names(descs : Seq[Desc]) : Seq[String] !{} =
    Seq.fold[Desc, Seq[String]](no_names, desc_name, descs)

define no_names(nothing : Unit) : Seq[String] !{} =
    return SeqNil

define desc_name(fields : Desc * Seq[String]) : Seq[String] !{} =
    case fields[0]
        Desc(name, _, _, _) =>
            return SeqCons(name, fields[1])

"""
    cyclic = text[:start] + folded + text[end:]
    with (
        source_overrides({path: cyclic.encode()}),
        pytest.raises(QiecDiagnosticError) as raised,
    ):
        loads(NAMES + "static assert both_hold()\n")
    assert raised.value.code == "qiec-deriving"
    assert "Fold calls desc_names calls Seq.fold" in str(raised.value)
    # the shipped library is whole again outside the scope
    loads(NAMES + "static assert both_hold()\n")
