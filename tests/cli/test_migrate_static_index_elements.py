"""A released static binder of an index sort is a value of no released body.

The one released body that reads the binder's name as a value reads a
constructor of that name, and the hop refuses it where it is written.
"""

from __future__ import annotations

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import Cut, tree_signature
from quivers.cli.migrations.v0_97_0_to_v0_98_0.static_index_elements import FEATURE
from tests.cli._migration_support import parse_at

HEAD = (
    b"index Dir = Fwd | Bwd\n\n"
    b"family Mode : Type\n    constructor Rev : Mode\n    constructor e : Mode\n\n"
)


def test_static_positions_and_captured_names_keep_their_source() -> None:
    source = FEATURE.probes[0].source
    assert hop.migrate(source) == source
    assert tree_signature(parse_at(hop.SOURCE_REVISION, source)) == tree_signature(
        parse_at(hop.TARGET_REVISION, source)
    )


@pytest.mark.parametrize("cut", FEATURE.cuts, ids=lambda cut: cut.name)
def test_a_constructor_under_a_static_binder_is_refused_where_written(cut: Cut) -> None:
    with pytest.raises(MigrationError) as caught:
        hop.migrate(cut.source)
    message = str(caught.value)
    assert f"line {cut.line}, column {cut.column}: " in message
    assert cut.replacement in message


@pytest.mark.parametrize(
    ("body", "line", "column"),
    [
        (b"    let e = int(e)\n    return e\n", 8, 17),
        (b"    return sum(for e : Dir. 1) + int(e)\n", 8, 38),
        (b"    let k = 1\n    return k + int(e)\n", 9, 20),
    ],
    ids=["the-value-of-a-let", "beside-a-tabulation", "after-a-let"],
)
def test_a_binding_captures_only_the_uses_in_its_body(
    body: bytes, line: int, column: int
) -> None:
    source = HEAD + b"define pick[e : Dir]() : Int !{} =\n" + body
    with pytest.raises(MigrationError, match=f"line {line}, column {column}: 'e' is a"):
        hop.migrate(source)


@pytest.mark.parametrize(
    "body",
    [
        b"    case m\n        e =>\n            return e\n",
        b"    return e -> e\n",
    ],
    ids=["a-pattern", "a-lambda"],
)
def test_a_pattern_and_a_lambda_capture_the_name(body: bytes) -> None:
    source = HEAD + b"define pick[e : Dir](m : Int) : Int !{} =\n" + body
    assert hop.migrate(source) == source


def test_a_renamed_binder_keeps_the_released_reading() -> None:
    renamed = FEATURE.cuts[0].source.replace(b"pick[e : Dir]", b"pick[d : Dir]")
    assert hop.migrate(renamed) == renamed


COUNTED = (
    b"family Mode : Type\n    constructor Rev : Mode\n    constructor e : Mode\n\n"
    b"object Row : FinSet 1\nobject Out : Real 1\n\n"
)


def test_a_constructor_under_a_static_count_is_refused_in_a_computation() -> None:
    source = COUNTED + b"define pick[e : Nat]() : Int !{} =\n    return int(e)\n"
    with pytest.raises(MigrationError, match="line 9, column 16: 'e' is a"):
        hop.migrate(source)


@pytest.mark.parametrize(
    ("header", "steps"),
    [
        (b"[e : Nat]", b"    let e = 1.0\n    let k = e + 1.0\n"),
        (b"[e : Nat](x : Real[Fin e])", b"    let k = 1.0\n"),
        (b"[e : Nat](e : Real)", b"    let k = e + 1.0\n"),
        (b"[n : Nat]", b"    let k = real(int(e))\n"),
    ],
    ids=["a-step", "a-size", "a-parameter", "another-binder"],
)
def test_a_program_that_reads_no_static_count_keeps_its_source(
    header: bytes, steps: bytes
) -> None:
    source = (
        COUNTED
        + b"program part"
        + header
        + b" : Row -> Out\n"
        + steps
        + b"    observe y : Row <- Normal(loc=k, scale=1.0)\n    return y\n"
    )
    assert hop.migrate(source) == source


def test_a_step_captures_only_the_uses_after_it() -> None:
    source = COUNTED + (
        b"program part[e : Nat] : Row -> Out\n"
        b"    let e = real(int(e))\n"
        b"    observe y : Row <- Normal(loc=e, scale=1.0)\n    return y\n"
    )
    with pytest.raises(MigrationError, match="line 9, column 22: 'e' is a"):
        hop.migrate(source)
