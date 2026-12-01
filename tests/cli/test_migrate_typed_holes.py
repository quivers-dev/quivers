"""The release hop for typed holes: an identity hop over a new token.

``?`` begins a value hole, a type hole, and a declaration hole at HEAD and
lexes nowhere at v0.72.0. These tests pin both halves of that claim and
that the hop passes ordinary v0.72.0 source through unchanged.
"""

from __future__ import annotations

import pytest

from quivers.cli.migrations._common import MigrationError
from tests.cli._migration_support import (
    assert_identity,
    migrate_feature,
    parse_at,
)

_HOLED = (
    b"define pick(b : Bool, x : Int) : Int !{} =\n"
    b"    if b then\n"
    b"        return x\n"
    b"    else\n"
    b"        return ?fallback\n"
    b"\n"
    b"define project(p : ?P) : ?P !{} =\n"
    b"    let y = ?todo : ?P\n"
    b"    return y\n"
    b"\n"
    b"?helper(n : Int) : Int\n"
)


def test_every_hole_form_parses_at_head() -> None:
    parse_at("HEAD", _HOLED)


@pytest.mark.parametrize(
    "source",
    [
        b"define f() : Int !{} =\n    return ?x\n",
        b"define f(p : ?P) : Int !{} =\n    return 1\n",
        b"?helper(n : Int) : Int\n",
    ],
    ids=["value-hole", "type-hole", "declaration-hole"],
)
def test_no_hole_form_parses_at_the_released_grammar(source: bytes) -> None:
    with pytest.raises(MigrationError):
        migrate_feature("typed_holes", source)


def test_the_hop_keeps_source_near_every_new_alternative() -> None:
    source = (
        b"family Box[A : Type] : Type\n"
        b"    constructor Wrap : A -> Box[A]\n"
        b"\n"
        b"define unwrap[A : Type](b : Box[A], d : A) : A !{} =\n"
        b"    let e = d\n"
        b"    return e\n"
    )
    assert_identity(source)
    assert migrate_feature("typed_holes", source) == source
