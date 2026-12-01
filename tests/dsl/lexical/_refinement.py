"""An application-only CCG and an agreement refinement of it."""

from __future__ import annotations

BASE = """object Word : FinSet 12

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
    let the <- lexeme("CCG.the", "the")
    let dog <- lexeme("CCG.dog", "dog")
    let sleeps <- lexeme("CCG.sleeps", "sleeps")
    return Morph(SeqCons(s, SeqCons(np, SeqCons(n, SeqCons(fwd, SeqCons(bwd, SeqCons(span, SeqCons(the, SeqCons(dog, SeqCons(sleeps, SeqNil))))))))))

deduction CCG : Word -> Word [start=S, depth=4] deriving (Eq, Show, Quote[Category via ccg_quote])
    atoms S, NP, N, Fwd, Bwd, span, the, dog, sleeps
    rule fwd_app : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X) #[learnable]
    rule bwd_app : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X) #[learnable]
    lexicon
        "the" : Fwd(NP, N) = the
        "dog", "dogs" : N = dog
        "sleeps", "sleep" : Bwd(S, NP) = sleeps
"""
"""The base: application only, blind to number."""

AGREE = """
deduction Agree : Word -> Word [start=S, depth=4]
    refines CCG
    atoms NP[num : Num], N[num : Num], sg, pl
    categories Num = sg, pl
    lexicon
        "the" : ∀ n in Num. Fwd(NP[n], N[n]) = the
        "dog" : N[sg] = dog
        "dogs" : N[pl] = dog
        "sleeps" : Bwd(S, NP[sg]) = sleeps
        "sleep" : Bwd(S, NP[pl]) = sleeps
"""
"""The refinement: nouns and verbs carry number, and the determiner passes it on."""

GRAMMATICAL = ("the dog sleeps", "the dogs sleep")
UNGRAMMATICAL = ("the dog sleep", "the dogs sleeps")
