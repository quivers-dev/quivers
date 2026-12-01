"""Computations with module parameters, specialized at every call.

``define describe(module R : Reader, i : R.Item)`` is generic over a module
the way a functor is: its body is checked once at the parameter's
signature, and each call is a call of its instance at the module passed.
"""

from __future__ import annotations

import pytest

from quivers.dsl import loads
from quivers.dsl.ast_nodes import QiecComputationDecl
from quivers.dsl.modules import ModuleError, interpret_source
from quivers.qiec import invoke_entry

READERS = """\
signature Reader
    family Item : Type
    define label(i : Item) : Int !{}

module Numbers
    export family Item : Type
        constructor Num : Int -> Item
    export define label(i : Item) : Int !{} =
        case i motive => Int
            Num(n) =>
                return n

module Doubles
    export family Item : Type
        constructor Twice : Int -> Item
    export define label(i : Item) : Int !{} =
        case i motive => Int
            Twice(n) =>
                return n + n

define describe(module R : Reader, i : R.Item) : Int !{} =
    let n <- R.label(i)
    return n + 1
"""


def test_a_generic_reader_is_written_once_and_used_on_two_modules() -> None:
    source = (
        READERS
        + """
define main(n : Int) : Int !{} =
    let a <- describe(Numbers, Numbers.Num(n))
    let b <- describe(Doubles, Doubles.Twice(n))
    return a + b
"""
    )
    flat = interpret_source(source)
    names = {
        statement.name
        for statement in flat.module.statements
        if isinstance(statement, QiecComputationDecl)
    }
    assert {
        "main.describe(main.Numbers):describe",
        "main.describe(main.Doubles):describe",
    } <= names
    assert "describe" not in names
    program = loads(source)
    assert float(invoke_entry(program.qiec, "main", (3,)).value) == 11.0


def test_a_call_at_the_same_module_reuses_one_instance() -> None:
    flat = interpret_source(
        READERS
        + """
define main(n : Int) : Int !{} =
    let a <- describe(Numbers, Numbers.Num(n))
    let b <- describe(Numbers, Numbers.Num(a))
    return b
"""
    )
    names = [
        statement.name
        for statement in flat.module.statements
        if isinstance(statement, QiecComputationDecl)
    ]
    assert names.count("main.describe(main.Numbers):describe") == 1


def test_the_generic_body_is_checked_at_the_signature() -> None:
    with pytest.raises(ModuleError) as caught:
        loads(
            READERS
            + """
define peek(module R : Reader, i : R.Item) : Int !{} =
    Numbers.label(i)
"""
        )
    assert caught.value.code == "module-abstraction"
    assert "main.peek#R:Item" in str(caught.value)


def test_a_module_argument_must_match_the_signature() -> None:
    with pytest.raises(ModuleError) as caught:
        loads(
            READERS
            + """
module Unlabelled
    export family Item : Type
        constructor Bare : Item

define main() : Int !{} =
    describe(Unlabelled, Unlabelled.Bare)
"""
        )
    assert caught.value.code == "signature-mismatch"
    assert "of parameter R" in str(caught.value)
    assert "exports no computation 'label'" in str(caught.value)


def test_a_value_where_a_module_is_expected_is_refused() -> None:
    with pytest.raises(ModuleError) as caught:
        loads(
            READERS
            + """
define main(n : Int) : Int !{} =
    describe(n, Numbers.Num(n))
"""
        )
    assert caught.value.code == "module-application"
    assert "module parameter R" in str(caught.value)


def test_a_module_where_a_value_is_expected_is_refused() -> None:
    with pytest.raises(ModuleError) as caught:
        loads(
            READERS
            + """
define main(n : Int) : Int !{} =
    let a = Numbers
    return n
"""
        )
    assert caught.value.code == "module-application"
    assert "main.Numbers is a module" in str(caught.value)


def test_a_call_with_too_few_arguments_is_refused() -> None:
    with pytest.raises(ModuleError) as caught:
        loads(
            READERS
            + """
define main(n : Int) : Int !{} =
    describe(Numbers)
"""
        )
    assert caught.value.code == "module-application"
    assert "takes more arguments than the call gives" in str(caught.value)
