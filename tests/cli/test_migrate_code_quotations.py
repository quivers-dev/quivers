"""The syntactic rows rewrite the code a code quotation quotes."""

from __future__ import annotations

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import migrate_with
from quivers.cli.migrations.v0_97_0_to_v0_98_0 import arity_lists, flat_products


def _migrate(source: bytes) -> bytes:
    """Migrate one file through the arity and product rows."""
    return migrate_with(
        (arity_lists.FEATURE, flat_products.FEATURE),
        source,
        source_revision=hop.SOURCE_REVISION,
        target_revision=hop.TARGET_REVISION,
    )


_DECLARATION = b"""meta define terms(name : String, a : SynType) : SynDecl !{} =
    let term = ([|
        family Term : Type
            constructor $name : $a * Term -> Term
            constructor Leaf : Int -> Term

            constructor Pair : Term * (Term * Term) -> Term
    |] : SynDecl)
    return term
"""


def test_a_quoted_declaration_is_rewritten_in_place() -> None:
    """Each edit lands at its bytes, the antiquotations and layout kept."""
    assert _migrate(_DECLARATION) == _DECLARATION.replace(
        b"$name : $a * Term -> Term", b"$name : $a, Term -> Term"
    ).replace(
        b"Pair : Term * (Term * Term) -> Term", b"Pair : Term, (Term * Term) -> Term"
    )


def test_a_migrated_quotation_is_left_as_written() -> None:
    """Contents already at the target surface have no edit, as a file has none.

    The migrated declaration still parses at v0.97.0 as a file, so the rows
    read it again; its quoted contents separate the arity by commas and
    parse only at the target revision, so migrating them again is the
    identity.
    """
    migrated = _migrate(_DECLARATION)
    assert migrated != _DECLARATION

    assert _migrate(migrated) == migrated


def test_a_quoted_type_is_read_as_a_type() -> None:
    source = (
        b"meta define pair() : SynType !{} =\n"
        b"    return ([| (Int * Int) * Bool |] : SynType)\n"
    )
    assert _migrate(source) == source.replace(
        b"(Int * Int) * Bool", b"Int * Int * Bool"
    )


def test_content_on_the_line_of_the_opening_bracket_is_refused() -> None:
    """The compiler reads a multi-line quotation from the line after ``[|``."""
    source = (
        b"meta define pair() : SynDecl !{} =\n"
        b"    return ([| effect E\n"
        b"    pick : $(([| (Int * Int) * Bool |] : SynType)) -> Bool |] : SynDecl)\n"
    )
    with pytest.raises(MigrationError, match="starts on the line after"):
        _migrate(source)


def test_a_quotation_inside_an_antiquotation_is_rewritten_once() -> None:
    """It is code of the file itself, and of no other quotation."""
    source = b"""meta define pair(t : SynType) : SynDecl !{} =
    let inner = ([| (Int * Int) * $t |] : SynType)
    let outer = ([|
        effect E
            pick : $(([| (Int * Int) * Bool |] : SynType)) * Int -> Bool
    |] : SynDecl)
    return outer
"""
    assert _migrate(source) == source.replace(
        b"([| (Int * Int) * $t |]", b"([| Int * Int * $t |]"
    ).replace(
        b"$(([| (Int * Int) * Bool |] : SynType)) * Int -> Bool",
        b"$(([| Int * Int * Bool |] : SynType)), Int -> Bool",
    )


def test_a_quotation_of_another_language_is_not_read() -> None:
    source = (
        b"define t() : Lambda.Term !{} =\n    return ([| x * y -> z |] : Lambda.Term)\n"
    )
    assert _migrate(source) == source


def test_contents_that_do_not_parse_are_refused_at_the_quotation() -> None:
    source = (
        b"meta define broken() : SynDecl !{} =\n"
        b"    let term = ([|\n"
        b"        family Term : Type\n"
        b"            constructor Pair : Term * * Term -> Term\n"
        b"    |] : SynDecl)\n"
        b"    return term\n"
    )
    with pytest.raises(
        MigrationError,
        match=(
            r"line 2, column 17: the hop reads this SynDecl quotation's contents "
            r"as v0\.97\.0 source, and they do not parse at line 4, column 37, "
            r"nor at v0\.98\.0$"
        ),
    ):
        _migrate(source)
