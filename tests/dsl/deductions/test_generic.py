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
    # width: 3 and 2; slashes: one in Fwd(NP, N), two in Bwd(Fwd(S, Raised), NP).
    assert _main(EXTENSIONS + READER, 3) == 3212


def test_the_reader_is_specialized_at_each_deduction() -> None:
    flat = interpret_source(EXTENSIONS + READER)
    names = {
        statement.name
        for statement in flat.module.statements
        if isinstance(statement, QiecComputationDecl)
    }
    assert {
        "main.width(main.Small):width",
        "main.width(main.Large):width",
        "main.slashes(main.Small):slashes",
        "main.slashes(main.Large):slashes",
    } <= names
    assert "width" not in names


def test_a_case_that_assumes_the_core_is_all_there_is_is_refused() -> None:
    error = _refusal(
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
    assert error.code == "module-abstraction"
    assert "no branch matches main.width#D:Item#abstract" in str(error)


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
    let a <- width(Plain, Plain.One)
    return a
"""
    )
    assert error.code == "signature-mismatch"
    assert "Deduction extends CCGCore takes a deduction" in str(error)


def test_a_deduction_that_types_the_core_otherwise_is_refused() -> None:
    error = _refusal(
        EXTENSIONS
        + READER
        + """
deduction Axiomatic : Word -> Word [start=S]
    extends CCGCore

define other(n : Int) : Int !{} =
    let a <- width(Axiomatic, Axiomatic.S)
    return a
"""
    )
    assert error.code == "signature-mismatch"
    assert "gives constructor 'span' the slots (item, item, item)" in str(error)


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
