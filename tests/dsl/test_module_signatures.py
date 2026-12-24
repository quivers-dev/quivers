"""Signatures: what a match requires, and what the checker refuses.

A module matches a signature when it exports every item with the specified
kind: abstract families with the specified parameters, families equal to a
type with that type, manifest declarations identically, and computations
at a type the specified one can call them at. Each refusal names the item
or the constraint that fails.
"""

from __future__ import annotations

import pytest

from quivers.dsl import loads
from quivers.dsl.modules import ModuleError
from quivers.dsl.parser import ParseError
from quivers.qiec import invoke_entry

WORLD_MODEL = """\
signature WorldModel
    family World : Type
    define pick(n : Int) : World !{}
    define holds(n : Int, w : World) : Bool !{}

module Boolean
    export family World : Type
        constructor Here : World
        constructor There : World
    export define pick(n : Int) : World !{} =
        if n > 0 then
            return Here
        else
            return There
    export define holds(n : Int, w : World) : Bool !{} =
        case w motive => Bool
            Here =>
                return n > 2
            There =>
                return false
"""


def _refused(source: str) -> ModuleError:
    with pytest.raises(ModuleError) as caught:
        loads(source)
    return caught.value


def test_a_matching_module_is_accepted_and_runs() -> None:
    program = loads(
        WORLD_MODEL
        + """
module Checked : WorldModel = Boolean

define main(n : Int) : Bool !{} =
    let w <- Checked.pick(n)
    Checked.holds(n, w)
"""
    )
    assert bool(invoke_entry(program.qiec, "main", (3,)).value) is True
    assert bool(invoke_entry(program.qiec, "main", (-3,)).value) is False


def test_a_missing_item_is_named() -> None:
    error = _refused(
        WORLD_MODEL
        + """
module Partial
    export family World : Type
        constructor Only : World
    export define pick(n : Int) : World !{} =
        return Only

module Bad : WorldModel = Partial
"""
    )
    assert error.code == "signature-mismatch"
    assert "exports no computation 'holds'" in str(error)
    assert error.diagnostic.location.line == 28


def test_an_item_of_another_kind_is_named() -> None:
    error = _refused(
        WORLD_MODEL
        + """
module Shifted
    export family World : Type
        constructor Only : World
    export define pick(n : Int) : World !{} =
        return Only
    export family holds : Type
        constructor Yes : holds

module Bad : WorldModel = Shifted
"""
    )
    assert error.code == "signature-mismatch"
    assert "'holds' is a family" in str(error)


def test_a_computation_at_another_type_is_named() -> None:
    error = _refused(
        WORLD_MODEL
        + """
module Wrong
    export family World : Type
        constructor Only : World
    export define pick(n : Int) : World !{} =
        return Only
    export define holds(n : Real, w : World) : Bool !{} =
        return true

module Bad : WorldModel = Wrong
"""
    )
    assert error.code == "signature-mismatch"
    message = str(error)
    assert "computation 'holds' does not have the specified type" in message
    assert "expected Real, got Int" in message


def test_a_computation_with_more_effects_is_refused() -> None:
    error = _refused(
        WORLD_MODEL
        + """
effect Log
    note : Int -> Unit

instance log : Log

module Noisy
    export family World : Type
        constructor Only : World
    export define pick(n : Int) : World !{log} =
        perform log.note(n)
        return Only
    export define holds(n : Int, w : World) : Bool !{} =
        return true

module Bad : WorldModel = Noisy
"""
    )
    assert error.code == "signature-mismatch"
    assert "computation 'pick'" in str(error)


def test_a_family_with_other_parameters_is_refused() -> None:
    error = _refused(
        """\
signature Container
    family Box[A : Type] : Type

module Plain
    export family Box : Type
        constructor Empty : Box

module Bad : Container = Plain
"""
    )
    assert error.code == "signature-mismatch"
    assert "family 'Box' takes 0 parameter(s)" in str(error)


def test_a_manifest_family_must_have_the_same_constructors() -> None:
    error = _refused(
        """\
signature Answers
    family Answer : Type
        constructor Yes : Answer
        constructor No : Answer

module Three
    export family Answer : Type
        constructor Yes : Answer
        constructor No : Answer
        constructor Maybe : Answer

module Bad : Answers = Three
"""
    )
    assert error.code == "signature-mismatch"
    assert "further constructor(s) Maybe" in str(error)


def test_a_manifest_effect_names_the_mismatched_operation() -> None:
    error = _refused(
        """\
signature Worlds
    effect World
        holds : Int -> Bool
        weight : Int -> Real
    instance world : World

module Interfaces
    export effect World
        holds : Int -> Bool
        weight : Int -> Int
    export instance world : World

module Bad : Worlds = Interfaces
"""
    )
    assert error.code == "signature-mismatch"
    assert "operation(s) weight have another type" in str(error)


def test_a_family_equal_to_a_type_must_be_that_type() -> None:
    error = _refused(
        """\
signature RealCarrier
    family T : Type = Real

module Ints
    export family T : Type = Int

module Bad : RealCarrier = Ints
"""
    )
    assert error.code == "signature-mismatch"
    assert "family 'T' is Int, and the signature says it is Real" in str(error)


def test_a_false_sharing_constraint_is_refused() -> None:
    error = _refused(
        WORLD_MODEL
        + """
signature Pair
    family World : Type
    family Entity : Type

module Other
    export family World : Type
        constructor Nope : World
    export family Entity : Type
        constructor E : Entity

module F(W : WorldModel, P : Pair with family World = W.World)
    export define f(n : Int) : Bool !{} =
        return true

module X = F(Boolean, Other)
"""
    )
    assert error.code == "sharing-mismatch"
    message = str(error)
    assert "`with family World = main.Boolean:World` does not hold" in message
    assert "World of main.Other is main.Other:World" in message


def test_a_true_sharing_constraint_makes_the_types_equal() -> None:
    program = loads(
        WORLD_MODEL
        + """
signature Pair
    family World : Type
    family Entity : Type

module Other
    export family World : Type = Boolean.World
    export family Entity : Type
        constructor E : Entity

module F(W : WorldModel, P : Pair with family World = W.World)
    export define f(n : Int, w : P.World) : Bool !{} =
        W.holds(n, w)

module X = F(Boolean, Other)

define main(n : Int) : Bool !{} =
    X.f(n, Boolean.Here)
"""
    )
    assert bool(invoke_entry(program.qiec, "main", (3,)).value) is True


def test_sharing_on_an_item_that_is_not_an_abstract_family_is_refused() -> None:
    error = _refused(
        WORLD_MODEL
        + """
module F(W : WorldModel with family pick = Int)
    export define f(n : Int) : Bool !{} =
        return true
"""
    )
    assert error.code == "signature-item"
    assert "`with family pick` names no abstract family" in str(error)


def test_a_program_given_in_full_is_a_manifest_item() -> None:
    signature = """\
object Row : FinSet 4
object Values : Real 1

signature Fixed
    program draw : Row -> Values
        let z <- sample Normal(loc=0.0, scale=1.0)
        return z
"""
    loads(
        signature
        + """
module Same : Fixed
    export program draw : Row -> Values
        let z <- sample Normal(loc=0.0, scale=1.0)
        return z
"""
    )
    error = _refused(
        signature
        + """
module Other : Fixed
    export program draw : Row -> Values
        let z <- sample Normal(loc=0.0, scale=2.0)
        return z
"""
    )
    assert error.code == "signature-mismatch"
    assert "program 'draw' differs from the signature's" in str(error)


def test_a_module_or_signature_with_a_body_in_a_signature_is_refused() -> None:
    error = _refused(
        """\
signature Bad
    module Inner
        export define x() : Int !{} =
            return 1
"""
    )
    assert error.code == "signature-item"
    assert "states a nested module by the signature it matches" in str(error)


def test_a_specification_outside_a_signature_is_refused() -> None:
    error = _refused(
        """\
define holds(n : Int) : Bool !{}

define main(n : Int) : Bool !{} =
    holds(n)
"""
    )
    assert error.code == "signature-item"
    assert "specifications belong in a `signature`" in str(error)


def test_imports_belong_at_the_top_of_a_file() -> None:
    with pytest.raises(ParseError, match="`import` belongs at the top of a file"):
        loads(
            """\
module Inner
    import lib
    export define x() : Int !{} =
        return 1
""",
            modules={"lib": "export define y() : Int !{} =\n    return 2\n"},
        )
