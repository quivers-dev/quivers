"""The modules feature of the release hop, beyond its declared cases.

Mangled generated names become qualified names only for the deductions the
file declares; authored names that merely contain ``__`` are untouched;
parser definitions count as deductions; an export of a name spelled like a
declaration keyword is parenthesized; and an export of an expression is
refused at the expression.
"""

from __future__ import annotations

import pytest

from quivers.cli.migrations.v0_72_0_to_v0_73_0.modules import (
    declaration_keywords,
    qualified_spelling,
)
from tests.cli._migration_support import (
    assert_migrates,
    assert_refused,
    migrate_feature,
)

_GRAMMAR = b"""object Term : FinSet 4

deduction G : Term -> Term [semiring=Boolean, start=S, depth=2]
    atoms S, A
    lexicon
        "a" : A = A
"""


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("G__Item", "G.Item"),
        ("G__read_goal__Outcomes", "G.read_goal.Outcomes"),
        ("G__classify__outcome_entry", "G.classify.outcome_entry"),
        ("G__rule_join", "G.rule_join"),
        ("H__Item", None),
        ("G", None),
        ("G__", None),
        ("G___hidden", None),
        ("Gx__Item", None),
    ],
)
def test_only_names_below_a_declared_deduction_are_respelled(
    text: str, expected: str | None
) -> None:
    assert qualified_spelling(text, frozenset({"G"})) == expected


def test_the_longest_deduction_prefix_wins() -> None:
    parents = frozenset({"G", "G__inner"})
    assert qualified_spelling("G__inner__Item", parents) == "G__inner.Item"


def test_comments_strings_and_other_files_deductions_are_untouched() -> None:
    source = _GRAMMAR + (
        b"\n# G__Item in a comment stays\n"
        b"define label(item : G__Item, other : H__Item) : String !{} =\n"
        b'    return "G__Item"\n'
    )
    expected = _GRAMMAR + (
        b"\n# G__Item in a comment stays\n"
        b"define label(item : G.Item, other : H__Item) : String !{} =\n"
        b'    return "G__Item"\n'
    )
    assert migrate_feature("modules", source) == expected


def test_a_parser_definition_is_a_deduction_for_the_rewrite() -> None:
    source = (
        b"object Cat : FreeResiduated(Atom, depth=1)\n"
        b"object Atom : {S, NP}\n"
        b"object Token : FinSet 2\n\n"
        b"define p = parser(terminal=Token, start=S, depth=1)\n\n"
        b"define keep(item : p__Item) : Bool !{} =\n"
        b"    return true\n"
    )
    migrated = migrate_feature("modules", source)
    assert b"item : p.Item" in migrated


def test_keyword_spelled_exports_are_parenthesized_and_others_kept() -> None:
    assert {"encoder", "decoder", "loss", "program", "deduction", "judgment"} <= (
        declaration_keywords()
    )
    assert "example" not in declaration_keywords()
    assert_migrates(
        b"object A : FinSet 2\n\nmorphism loss : A -> A\nmorphism example : A -> A\n\n"
        b"export example\nexport loss\n",
        b"object A : FinSet 2\n\nmorphism loss : A -> A\nmorphism example : A -> A\n\n"
        b"export example\nexport (loss)\n",
        feature="modules",
    )


def test_an_expression_export_is_refused_at_the_expression() -> None:
    assert_refused(
        b"object A : FinSet 2\nmorphism f : A -> A\n\nexport f.dagger\n",
        line=4,
        column=8,
        contains="define exported = f.dagger and export exported",
        feature="modules",
    )
