"""Quote[T via q]: the fold a signature morphism induces on a generated item family."""

from __future__ import annotations

import pytest

from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

from tests.dsl.meta._support import ValueSampler, compile_source, plain, run

SAMPLES = 150
"""Random chart items each comparison is checked on."""

GRAMMAR = """object Word : FinSet 12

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

meta define slash(constructor : String, image : String) : MorphClause !{} =
    return MorphClause(constructor, ValueCall(image, SeqCons(ValueVar("arg0"), SeqCons(ValueVar("arg1"), SeqNil))))

meta define ccg_quote : Morph !{} =
    let s <- atom("CCG.S", "S")
    let np <- atom("CCG.NP", "NP")
    let n <- atom("CCG.N", "N")
    let fwd <- slash("CCG.Fwd", "Over")
    let bwd <- slash("CCG.Bwd", "Under")
    let span = MorphClause("CCG.span", ValueCall("Spanned", SeqCons(ValueVar("arg0"), SeqCons(ValueVar("arg1"), SeqCons(ValueVar("arg2"), SeqNil)))))
    let every <- lexeme("CCG.every", "every")
    let some <- lexeme("CCG.some", "some")
    let the <- lexeme("CCG.the", "the")
    let dog <- lexeme("CCG.dog", "dog")
    let cat <- lexeme("CCG.cat", "cat")
    let man <- lexeme("CCG.man", "man")
    let park <- lexeme("CCG.park", "park")
    let barks <- lexeme("CCG.barks", "barks")
    let sleeps <- lexeme("CCG.sleeps", "sleeps")
    let sees <- lexeme("CCG.sees", "sees")
    let likes <- lexeme("CCG.likes", "likes")
    let near <- lexeme("CCG.near", "near")
    return Morph(SeqCons(s, SeqCons(np, SeqCons(n, SeqCons(fwd, SeqCons(bwd, SeqCons(span, SeqCons(every, SeqCons(some, SeqCons(the, SeqCons(dog, SeqCons(cat, SeqCons(man, SeqCons(park, SeqCons(barks, SeqCons(sleeps, SeqCons(sees, SeqCons(likes, SeqCons(near, SeqNil)))))))))))))))))))

deduction CCG : Word -> Word [semiring=LogProb, start=S, depth=4] deriving (Eq, Show, Quote[Category via ccg_quote])
    atoms S, NP, N, Fwd, Bwd, span, every, some, the, dog, cat, man, park, barks, sleeps, sees, likes, near
    rule fwd_app : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X)
    rule bwd_app : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X)
    lexicon
        "every" : Fwd(NP, N) = every
        "some" : Fwd(NP, N) = some
        "the" : Fwd(NP, N) = the
        "dog" : N = dog
        "cat" : N = cat
        "man" : N = man
        "park" : N = park
        "barks" : Bwd(S, NP) = barks
        "sleeps" : Bwd(S, NP) = sleeps
        "sees" : Fwd(Bwd(S, NP), NP) = sees
        "likes" : Fwd(Bwd(S, NP), NP) = likes
        "near" : Fwd(Bwd(N, N), NP) = near

define reify(x : CCG.Item) : Category !{} =
    case x
        CCG.S =>
            return Atom("S")
        CCG.NP =>
            return Atom("NP")
        CCG.N =>
            return Atom("N")
        CCG.Fwd(result, argument) =>
            let r <- reify(result)
            let a <- reify(argument)
            return Over(r, a)
        CCG.Bwd(result, argument) =>
            let r <- reify(result)
            let a <- reify(argument)
            return Under(r, a)
        CCG.span(start, stop, category) =>
            let c <- reify(category)
            return Spanned(start, stop, c)
        CCG.every =>
            return Lexeme("every")
        CCG.some =>
            return Lexeme("some")
        CCG.the =>
            return Lexeme("the")
        CCG.dog =>
            return Lexeme("dog")
        CCG.cat =>
            return Lexeme("cat")
        CCG.man =>
            return Lexeme("man")
        CCG.park =>
            return Lexeme("park")
        CCG.barks =>
            return Lexeme("barks")
        CCG.sleeps =>
            return Lexeme("sleeps")
        CCG.sees =>
            return Lexeme("sees")
        CCG.likes =>
            return Lexeme("likes")
        CCG.near =>
            return Lexeme("near")
"""
"""A CCG whose generated item family is reified twice: by a derived ``Quote``
and by the hand-written ``reify``, whose body spans 60 lines of case analysis."""


@pytest.fixture(scope="module")
def grammar():
    return compile_source(GRAMMAR)


def _items(module):
    sampler = ValueSampler(module, seed=491)
    return [sampler.sample("CCG.Item", 4) for _ in range(SAMPLES)]


def test_derived_quote_reproduces_the_hand_written_reifier(grammar) -> None:
    roots = set()
    for item in _items(grammar):
        derived = run(grammar, "CCG.Item.quote", item)
        assert plain(derived) == plain(run(grammar, "reify", item))
        roots.add(str(run(grammar, "CCG.Item.show", item)).split("(")[0])
    assert {"CCG.span", "CCG.Fwd", "CCG.Bwd", "CCG.S"} <= roots
    assert len(roots) > 10


def test_derived_item_equality_agrees_with_the_deduction_s_own(grammar) -> None:
    items = _items(grammar)
    for left, right in zip(items, [*items[1:], items[0]], strict=True):
        for x, y in ((left, right), (left, left)):
            assert bool(run(grammar, "CCG.Item.eq", x, y)) == bool(
                run(grammar, "CCG.eq", x, y)
            )


def test_quote_refuses_a_morphism_missing_a_constructor() -> None:
    source = GRAMMAR.replace("SeqCons(near, SeqNil)", "SeqNil")
    with pytest.raises(QiecDiagnosticError) as raised:
        compile_source(source)
    assert raised.value.code == "qiec-deriving"
    assert "the morphism has no clause for constructor CCG.near" in raised.value.message


def test_quote_refuses_a_clause_for_a_foreign_constructor() -> None:
    source = GRAMMAR.replace(
        'let near <- lexeme("CCG.near", "near")',
        'let near <- lexeme("CCG.far", "near")',
    )
    with pytest.raises(QiecDiagnosticError) as raised:
        compile_source(source)
    assert (
        "clause for CCG.far, which is not a constructor of CCG.Item"
        in raised.value.message
    )
