"""The modules feature of the release hop, beyond its declared cases.

Mangled generated names become qualified names below every declaration the
file declares, whatever its kind; authored names that merely contain ``__``
are untouched, as are names the file binds at a declaration or a local
binder and the structural names the ``binding_arities`` feature respells
exactly; an export of a name spelled like a
declaration keyword is parenthesized; and an export of an expression is
refused at the expression.
"""

from __future__ import annotations

import pytest

from quivers.cli.migrations import compose_migration
from quivers.dsl import parse
from quivers.dsl.ast_nodes import (
    LetExprMethodCall,
    LetExprUnaryOp,
    LetExprVar,
    LossDecl,
)
from quivers.cli.migrations.v0_72_0_to_v0_73_0.modules import (
    declaration_keywords,
    qualified_spelling,
)
from tests.cli._migration_support import (
    assert_migrates,
    assert_refused,
    migrate_feature,
    migrate_release,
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
        ("G__0", None),
        ("G__Item__0", None),
        ("Gx__Item", None),
    ],
)
def test_only_names_below_a_declared_parent_are_respelled(
    text: str, expected: str | None
) -> None:
    assert qualified_spelling(text, frozenset({"G"})) == expected


def test_the_longest_parent_prefix_wins() -> None:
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


_SCOPED = b"""signature Scope
    sorts
        Expr : object
    binders
        Bind : binds (x : Expr) in (body : Expr) -> Expr

interpret evaluate [structure=cartesian] : Scope -> Real
    rule Bind = choose

"""


def test_names_a_syntax_or_an_interpretation_generates_are_respelled() -> None:
    source = _SCOPED + (
        b"define choose[Env : Type](body : Scope__ScopedProof_Expr[Real, "
        b"Scope__ScopedFrame_Expr[Env, Real]] * Env) : Real !{} =\n"
        b"    let first <- evaluate__apply_Bind_0[Env](body, 2.0)\n"
        b"    return first\n\n"
        b"define binding_example() : Real !{} =\n"
        b"    let proof = construct Scope__ScopedRule_Bind[Real, Scope__ScopedEmpty]"
        b"(x) as Scope__ScopedProof_Expr[Real, Scope__ScopedEmpty]\n"
        b"    evaluate(proof)\n"
    )
    migrated = migrate_release(source)
    assert b"__" not in migrated
    for spelled in (
        b"Scope.ScopedProof_Expr[Real, Scope.ScopedFrame_Expr[Env, Real]]",
        b"evaluate.apply_Bind_0[Env](body, 2.0)",
        b"Scope.ScopedRule_Bind[Real, Scope.ScopedEmpty](x) "
        b": Scope.ScopedProof_Expr[Real, Scope.ScopedEmpty]",
    ):
        assert spelled in migrated


def test_names_the_file_binds_keep_their_spelling() -> None:
    source = _SCOPED + (
        b"define evaluate__helper() : Real !{} =\n"
        b"    let evaluate__part = 1.0\n"
        b"    let Scope__total = evaluate__part + 1.0\n"
        b"    return Scope__total + evaluate__apply_Bind_0\n"
    )
    migrated = migrate_release(source)
    assert b"define evaluate__helper()" in migrated
    assert b"let evaluate__part = 1.0" in migrated
    assert b"let Scope__total = evaluate__part + 1.0" in migrated
    assert b"return Scope__total + evaluate.apply_Bind_0" in migrated


def test_structural_names_respelled_exactly_are_left_to_their_feature() -> None:
    source = (
        b"signature Tiny\n    sorts\n        Term : object [dim=2]\n"
        b"    constructors\n        Red : -> Term\n\n"
        b"define keep(point : Tiny__TermValue, other : Tiny__Extra) : Bool !{} =\n"
        b"    return true\n"
    )
    migrated = migrate_release(source)
    assert b"point : Tiny.Term, other : Tiny.Extra" in migrated


def test_a_decoder_method_call_walks_to_the_method_call_it_was() -> None:
    source = (
        b"signature LF\n    sorts\n        Term : object [dim=4]\n"
        b"    constructors\n        Leaf : -> Term\n\n"
        b"encoder C : LF\n\n"
        b"decoder D : LF [depth=2]\n    body |-> recursive\n\n"
        b"loss reconstruction [weight=1.0, on=decoder(D)]\n"
        b"    -D.log_prob(term, C(term))\n"
    )
    migrated = compose_migration("v0.73.0", "HEAD")(migrate_release(source))
    assert b"-D.log_prob(term, C(term))" in migrated
    (loss,) = (
        item for item in parse(migrated).statements if isinstance(item, LossDecl)
    )
    assert isinstance(loss.body, LetExprUnaryOp)
    method = loss.body.operand
    assert isinstance(method, LetExprMethodCall)
    assert isinstance(method.receiver, LetExprVar)
    assert (method.receiver.name, method.method) == ("D", "log_prob")


def test_keyword_spelled_exports_are_parenthesized_and_others_kept() -> None:
    assert {"encoder", "decoder", "loss", "program", "deduction"} <= (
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
