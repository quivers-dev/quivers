"""Generic code over any extension of a deduction signature.

``define width(module D : Deduction extends CCGCore, item : D.Item)`` is
checked once, at a skolem of ``CCGCore``'s items that has the core's
constructors and one more standing for every extension's own, and each
call is specialized at the deduction passed. One reader works across two
different extensions; the checker refuses a case that assumes the core is
all there is, a constructor the core does not have, and a deduction that
does not extend the core.
"""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.ast_nodes import QiecComputationDecl
from quivers.dsl.modules import ModuleError, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import invoke_entry

from tests.dsl.deductions._generic import EXTENSIONS, READER


def _main(source: str, n: int) -> int:
    """Load a source and run its ``main`` on the reference machine."""
    module = loads(source).qiec
    assert module is not None
    value = invoke_entry(module, "main", (n,)).value
    assert isinstance(value, torch.Tensor | int)
    return int(value)


def _refusal(source: str) -> ModuleError:
    """The module error loading a source raises."""
    with pytest.raises(ModuleError) as caught:
        loads(source)
    return caught.value


def test_one_reader_works_across_two_extensions_of_the_core() -> None:
    # One slash in Fwd(NP, N), two in Bwd(Fwd(S, Raised), NP) and in
    # Fwd(Bwd(S, NP), NP): the readers work on a lexicalized extension, on one
    # with composition, and on one with no lexicon, whose spans hold items.
    assert _main(EXTENSIONS + READER, 3) == 122


def test_the_reader_is_specialized_at_each_deduction() -> None:
    flat = interpret_source(EXTENSIONS + READER)
    names = {
        statement.name
        for statement in flat.module.statements
        if isinstance(statement, QiecComputationDecl)
    }
    assert {
        "main.category(main.Small):category",
        "main.category(main.Axiomatic):category",
        "main.reversed(main.Large):reversed",
        "main.slashes(main.Small):slashes",
        "main.slashes(main.Large):slashes",
        "main.slashes(main.Axiomatic):slashes",
    } <= names
    assert "category" not in names


def test_generic_code_holds_an_open_slot_abstractly() -> None:
    # Whether span's first slots are positions is the extension's to fix:
    # Int in a lexicalized deduction, an item in one with no lexicon. So
    # generic code may pass them on but not subtract them.
    error = _refusal(
        EXTENSIONS
        + """
define width(module D : Deduction extends CCGCore, item : D.Item) : Int !{} =
    case item
        D.span(i, j, category) =>
            return j - i
        _ =>
            return 0
"""
    )
    assert error.code == "module-abstraction"
    assert "`-` is not defined at the type of slot 1 of D.span" in str(error)


def test_a_case_that_assumes_the_core_is_all_there_is_is_refused() -> None:
    with pytest.raises(QiecDiagnosticError) as refused:
        loads(
            EXTENSIONS
            + """
define width(module D : Deduction extends CCGCore, item : D.Item) : Int !{} =
    case item
        D.span(i, j, category) =>
            return j - i
        D.S =>
            return 0
        D.NP =>
            return 0
        D.N =>
            return 0
        D.Fwd(a, b) =>
            return 0
        D.Bwd(a, b) =>
            return 0
"""
        )
    assert refused.value.code == "qiec-coverage"
    assert ": D.Item is abstract here" in str(refused.value)
    assert "add a wildcard or variable arm" in str(refused.value)


def test_generic_code_cannot_name_an_extensions_constructor() -> None:
    error = _refusal(
        EXTENSIONS
        + """
define raised(module D : Deduction extends CCGCore, item : D.Item) : Int !{} =
    case item
        D.Raised =>
            return 1
        _ =>
            return 0
"""
    )
    assert error.code == "name-unknown"
    assert "exports no 'Raised'" in str(error)


def test_an_extension_of_the_extension_names_its_constructor() -> None:
    total = _main(
        EXTENSIONS
        + """
define raised(module D : Deduction extends Composition, item : D.Item) : Int !{} =
    case item
        D.Raised =>
            return 1
        _ =>
            return 0

define main(n : Int) : Int !{} =
    let a <- raised(Large, Large.Raised)
    let b <- raised(Large, Large.S)
    return a * 10 + b
""",
        0,
    )
    assert total == 10


def test_a_deduction_not_extending_the_core_is_refused() -> None:
    error = _refusal(
        EXTENSIONS
        + READER
        + """
define small_only(module D : Deduction extends Composition, item : D.Item) : Int !{} =
    case item
        _ =>
            return 0

define other(n : Int) : Int !{} =
    let a <- small_only(Small, Small.S)
    return a
"""
    )
    assert error.code == "signature-mismatch"
    assert "deduction Small does not extend deduction signature Composition" in str(
        error
    )


def test_a_module_passed_for_a_deduction_is_refused() -> None:
    error = _refusal(
        EXTENSIONS
        + READER
        + """
module Plain
    export family Item : Type
        constructor One : Item

define other(n : Int) : Int !{} =
    let a <- category(Plain, Plain.One)
    return a
"""
    )
    assert error.code == "signature-mismatch"
    assert "Deduction extends CCGCore takes a deduction" in str(error)


def test_a_deduction_that_types_a_fixed_slot_otherwise_is_refused() -> None:
    # The core's rules fill span's third slot with categories, so it holds
    # an item in every extension; a rule making it a position breaks that.
    error = _refusal(
        EXTENSIONS
        + READER
        + """
deduction Odd : Word -> Word [start=S]
    extends CCGCore
    lexicon Words
    rule zero : span(I, J, X) |- span(I, J, 0)

define other(n : Int) : Int !{} =
    let a <- slashes(Odd, Odd.S)
    return a
"""
    )
    assert error.code == "signature-mismatch"
    # The numeral makes span's third slot a position, and with it every slot
    # a shared variable connects to it, such as Fwd's.
    assert "gives constructor 'Fwd' the slots (int, int)" in str(error)
    assert "Deduction extends CCGCore the slots (item, item)" in str(error)


def test_a_signature_bound_must_name_a_deduction_signature() -> None:
    error = _refusal(
        EXTENSIONS
        + """
define width(module D : Deduction extends Words, item : D.Item) : Int !{} =
    case item
        _ =>
            return 0
"""
    )
    assert error.code == "signature-item"
    assert "'Words' is not a deduction signature" in str(error)
