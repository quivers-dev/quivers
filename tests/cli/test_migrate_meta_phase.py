"""The release hop's meta-phase feature: old names survive, new forms are new."""

from __future__ import annotations

import pytest

from quivers.cli.migrations._common import MigrationError

from tests.cli._migration_support import (
    assert_identity,
    migrate_feature,
    migrate_release,
    parse_at,
)

NEW_FORMS = b"""family Term : Type deriving (Eq, Quote[Term via q])
    constructor Leaf : Int -> Term

meta define q : Morph !{} =
    return Morph(SeqNil)

static assert 1 + 1 == 2

$gen[Int](1, "x")

deriving (Show) for Term
"""


def test_names_spelled_like_the_new_words_pass_through() -> None:
    source = b"""define assert(meta : Int) : Int !{} =
    let static = meta + 1
    let via <- assert(static)
    return via
"""
    assert_identity(source)
    assert migrate_feature("meta_phase", source) == source


def test_an_exported_name_spelled_meta_is_parenthesized() -> None:
    source = b"""object A : FinSet 2
object B : FinSet 2

morphism meta : A -> B

export meta
"""
    assert migrate_release(source).endswith(b"export (meta)\n")


def test_the_new_forms_parse_only_at_head() -> None:
    parse_at("HEAD", NEW_FORMS)
    with pytest.raises(MigrationError):
        migrate_release(NEW_FORMS)
