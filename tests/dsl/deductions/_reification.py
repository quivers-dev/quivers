"""A CCG core with a reification, extended by composition and two lexicons."""

from __future__ import annotations

SOURCE = """\
object Word : FinSet 8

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

meta define spanned(constructor : String) : MorphClause !{} =
    return MorphClause(constructor, ValueCall("Spanned", SeqCons(ValueVar("arg0"), SeqCons(ValueVar("arg1"), SeqCons(ValueVar("arg2"), SeqNil)))))

meta define core_quote : Morph !{} =
    let s <- atom("CCGCore.S", "S")
    let np <- atom("CCGCore.NP", "NP")
    let n <- atom("CCGCore.N", "N")
    let fwd <- pair("CCGCore.Fwd", "Over")
    let bwd <- pair("CCGCore.Bwd", "Under")
    let span <- spanned("CCGCore.span")
    return Morph(SeqCons(s, SeqCons(np, SeqCons(n, SeqCons(fwd, SeqCons(bwd, SeqCons(span, SeqNil)))))))

meta define words_quote : Morph !{} =
    let the <- lexeme("Words.the", "the")
    let dog <- lexeme("Words.dog", "dog")
    let barks <- lexeme("Words.barks", "barks")
    return Morph(SeqCons(the, SeqCons(dog, SeqCons(barks, SeqNil))))

deduction signature CCGCore deriving (Quote[Category via core_quote])
    atoms S, NP, N, Fwd, Bwd, span
    rule fwd_app : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X)
    rule bwd_app : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X)

deduction signature Composition
    extends CCGCore
    rule fwd_comp : span(I, K, Fwd(X, Y)), span(K, J, Fwd(Y, Z)) |- span(I, J, Fwd(X, Z))

lexicon Words for CCGCore
    atoms the, dog, barks
    "the" : Fwd(NP, N) = the
    "dog" : N = dog
    "barks" : Bwd(S, NP) = barks

deduction Grammar : Word -> Word [start=S, depth=3] deriving (Quote[Category via words_quote])
    extends CCGCore, Composition
    lexicon Words
"""
