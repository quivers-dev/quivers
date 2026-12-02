"""Derived instances for record and variant fields."""

from __future__ import annotations

from tests.dsl.meta._support import as_int, compile_source, plain, run

ROWS = """
record Reading {second : Int, first : Int}

family Result : Type deriving (Eq, Ord, Hash, Show)
    constructor Record : Reading -> Result
    constructor Variant : <value : Int, empty, nested : {n : Int}> -> Result

define record_order() : Int !{} =
    Result.ord(Record({first = 1, second = 5}), Record({first = 2, second = 3}))

define record_show() : String !{} =
    Result.show(Record({first = 1, second = 5}))

define variants_equal() : Bool !{} =
    Result.eq(Variant(<nested = {n = 9}>), Variant(<nested = {n = 9}>))

define variant_order() : Int !{} =
    Result.ord(Variant(<value = 2>), Variant(<empty>))

define variant_show() : String !{} =
    let value <- Result.show(Variant(<value = 3>))
    let empty <- Result.show(Variant(<empty>))
    let nested <- Result.show(Variant(<nested = {n = 9}>))
    return value + " " + empty + " " + nested

define variant_hash() : Int !{} =
    Result.hash(Variant(<value = 3>))
"""


def test_deriving_visits_record_fields_in_their_declared_order() -> None:
    module = compile_source(ROWS)
    assert as_int(run(module, "record_order")) == 1
    assert run(module, "record_show") == "Record({second = 5, first = 1})"


def test_deriving_checks_alternatives_and_recurses_into_variant_payloads() -> None:
    module = compile_source(ROWS)
    assert plain(run(module, "variants_equal")) is True
    assert as_int(run(module, "variant_order")) == -1
    assert run(module, "variant_show") == (
        "Variant(<value = 3>) Variant(<empty>) Variant(<nested = {n = 9}>)"
    )
    reordered = ROWS.replace(
        "<value : Int, empty, nested : {n : Int}>",
        "<empty, nested : {n : Int}, value : Int>",
    )
    assert as_int(run(module, "variant_hash")) == as_int(
        run(compile_source(reordered), "variant_hash")
    )
