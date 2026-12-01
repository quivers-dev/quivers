"""The generated naturality law of reification along a deduction extension."""

from __future__ import annotations

import pytest

from quivers.dsl import parse
from quivers.dsl.meta import expand_meta
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.testing.runner import check_module, run_test

SOURCE = """object Word : FinSet 4

family Category : Type deriving (Eq)
    constructor Atom : String -> Category
    constructor Over : Category * Category -> Category
    constructor Under : Category * Category -> Category
    constructor Spanned : Int * Int * Category -> Category
    constructor Lexeme : String -> Category

meta define atom(constructor : String, label : String) : MorphClause !{} =
    return MorphClause(constructor, ValueCall("Atom", SeqCons(ValueString(label), SeqNil)))

meta define lexeme(constructor : String, label : String) : MorphClause !{} =
    return MorphClause(constructor, ValueCall("Lexeme", SeqCons(ValueString(label), SeqNil)))

meta define pair(constructor : String, image : String) : MorphClause !{} =
    return MorphClause(constructor, ValueCall(image, SeqCons(ValueVar("arg0"), SeqCons(ValueVar("arg1"), SeqNil))))

meta define spanned(constructor : String, image : String) : MorphClause !{} =
    return MorphClause(constructor, ValueCall(image, SeqCons(ValueVar("arg0"), SeqCons(ValueVar("arg1"), SeqCons(ValueVar("arg2"), SeqNil)))))

meta define named(constructor : String, image : String) : MorphClause !{} =
    return MorphClause(constructor, ValueVar(image))

meta define core_quote : Morph !{} =
    let s <- atom("Core.S", "S")
    let np <- atom("Core.NP", "NP")
    let n <- atom("Core.N", "N")
    let fwd <- pair("Core.Fwd", "Over")
    let span <- spanned("Core.span", "Spanned")
    let the <- lexeme("Core.the", "the")
    let dog <- lexeme("Core.dog", "dog")
    return Morph(SeqCons(s, SeqCons(np, SeqCons(n, SeqCons(fwd, SeqCons(span, SeqCons(the, SeqCons(dog, SeqNil))))))))

meta define ext_quote : Morph !{} =
    let s <- atom("Ext.S", "S")
    let np <- atom("Ext.NP", "NP")
    let n <- atom("Ext.N", "N")
    let fwd <- pair("Ext.Fwd", "Over")
    let bwd <- pair("Ext.Bwd", "Under")
    let span <- spanned("Ext.span", "Spanned")
    let the <- lexeme("Ext.the", "the")
    let dog <- lexeme("Ext.dog", "dog")
    let barks <- lexeme("Ext.barks", "barks")
    return Morph(SeqCons(s, SeqCons(np, SeqCons(n, SeqCons(fwd, SeqCons(bwd, SeqCons(span, SeqCons(the, SeqCons(dog, SeqCons(barks, SeqNil))))))))))

meta define inclusion : Morph !{} =
    let s <- named("Core.S", "Ext.S")
    let np <- named("Core.NP", "Ext.NP")
    let n <- named("Core.N", "Ext.N")
    let fwd <- pair("Core.Fwd", "Ext.Fwd")
    let span <- spanned("Core.span", "Ext.span")
    let the <- named("Core.the", "Ext.the")
    let dog <- named("Core.dog", "Ext.dog")
    return Morph(SeqCons(s, SeqCons(np, SeqCons(n, SeqCons(fwd, SeqCons(span, SeqCons(the, SeqCons(dog, SeqNil))))))))

deduction Core : Word -> Word [semiring=Boolean, start=S, depth=3] deriving (Quote[Category via core_quote], Include[Ext.Item via inclusion])
    atoms S, NP, N, Fwd, span, the, dog
    rule fwd_app : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X)
    lexicon
        "the" : Fwd(NP, N) = the
        "dog" : N = dog

deduction Ext : Word -> Word [semiring=Boolean, start=S, depth=3] deriving (Quote[Category via ext_quote])
    atoms S, NP, N, Fwd, Bwd, span, the, dog, barks
    rule fwd_app : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X)
    rule bwd_app : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X)
    lexicon
        "the" : Fwd(NP, N) = the
        "dog" : N = dog
        "barks" : Bwd(S, NP) = barks

$quote_naturality("Core.Item", "Ext.Item", "Category")
"""


def _law(source: str):
    expansion = expand_meta(parse(source), module_name="law", file_path="law.qvr")
    (law,) = [item for item in expansion.module.tests if item.kind == "property"]
    checked = check_module(expansion.module, "law.qvr")
    return law, run_test(checked, law)


def test_the_generated_naturality_law_holds_for_a_faithful_inclusion() -> None:
    law, result = _law(SOURCE)
    assert law.name == (
        "reification of Core.Item is natural along its inclusion into Ext.Item"
    )
    assert result.status == "passed", result.message


def test_the_generated_naturality_law_fails_for_an_unfaithful_inclusion() -> None:
    broken = SOURCE.replace('named("Core.NP", "Ext.NP")', 'named("Core.NP", "Ext.N")')
    _, result = _law(broken)
    assert result.status == "failed"


def test_an_inclusion_must_cover_the_core() -> None:
    broken = SOURCE.replace(
        'let dog <- named("Core.dog", "Ext.dog")\n    return Morph(SeqCons(s, SeqCons(np, SeqCons(n, SeqCons(fwd, SeqCons(span, SeqCons(the, SeqCons(dog, SeqNil))))))))',
        "return Morph(SeqCons(s, SeqCons(np, SeqCons(n, SeqCons(fwd, SeqCons(span, SeqCons(the, SeqNil)))))))",
    )
    with pytest.raises(QiecDiagnosticError, match="no clause for constructor Core.dog"):
        expand_meta(parse(broken), module_name="law", file_path="law.qvr")
