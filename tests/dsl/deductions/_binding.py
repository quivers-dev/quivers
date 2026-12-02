"""A core with a binding rule, an extension adding a binder, and folds."""

from __future__ import annotations

SOURCE = """\
object Word : FinSet 8

family Term : Type deriving (Eq)
    constructor Const : String -> Term
    constructor Unary : String * Term -> Term
    constructor Node : String * Term * Term -> Term
    constructor Spanned : Int * Int * Term * Term -> Term
    constructor Index : Int -> Term

meta define konst(constructor : String, label : String) : MorphClause !{} =
    return MorphClause(constructor, ValueCall("Const", SeqCons(ValueString(label), SeqNil)))

meta define unary(constructor : String, label : String) : MorphClause !{} =
    return MorphClause(constructor, ValueCall("Unary", SeqCons(ValueString(label), SeqCons(ValueVar("arg0"), SeqNil))))

meta define node(constructor : String, label : String) : MorphClause !{} =
    return MorphClause(constructor, ValueCall("Node", SeqCons(ValueString(label), SeqCons(ValueVar("arg0"), SeqCons(ValueVar("arg1"), SeqNil)))))

meta define spanned(constructor : String) : MorphClause !{} =
    return MorphClause(constructor, ValueCall("Spanned", SeqCons(ValueVar("arg0"), SeqCons(ValueVar("arg1"), SeqCons(ValueVar("arg2"), SeqCons(ValueVar("arg3"), SeqNil))))))

meta define index(constructor : String) : MorphClause !{} =
    return MorphClause(constructor, ValueCall("Index", SeqCons(ValueVar("arg0"), SeqNil)))

meta define core_quote : Morph !{} =
    let s <- konst("Core.S", "S")
    let np <- konst("Core.NP", "NP")
    let bwd <- node("Core.Bwd", "bwd")
    let span <- spanned("Core.span")
    let app <- node("Core.App", "app")
    let var <- unary("Core.Var", "var")
    let lam <- node("Core.Lam", "lam")
    let bound <- index("Core.bound")
    return Morph(SeqCons(s, SeqCons(np, SeqCons(bwd, SeqCons(span, SeqCons(app, SeqCons(var, SeqCons(lam, SeqCons(bound, SeqNil)))))))))

meta define grammar_quote : Morph !{} =
    let every <- unary("Quantifiers.Every", "every")
    let ex <- node("Quantifiers.Ex", "ex")
    let bark <- konst("Words.bark", "bark")
    let someone <- konst("QWords.someone", "someone")
    return Morph(SeqCons(every, SeqCons(ex, SeqCons(bark, SeqCons(someone, SeqNil)))))

deduction signature Core deriving (Quote[Term via core_quote])
    atoms S, NP, Bwd, span, App, Var
    binders Lam
    rule bwd_app : span(I, K, Y, A), span(K, J, Bwd(X, Y), F) |- span(I, J, X, App(F, A))
    rule contract : span(I, J, X, App(Lam(V, B), A)) |- span(I, J, X, B)

deduction signature Quantifiers
    extends Core
    atoms Every
    binders Ex
    rule close : span(I, J, S, Ex(V, B)) |- span(I, J, S, Every(B))

lexicon Words for Core
    atoms bark
    "barks" : Bwd(S, NP) = Lam(x, App(bark, Var(x)))

lexicon QWords for Quantifiers
    atoms someone
    "someone" : NP = Ex(y, App(someone, Var(y)))

deduction Grammar : Word -> Word [start=S, depth=4] deriving (Quote[Term via grammar_quote])
    extends Core, Quantifiers
    lexicon Words, QWords
"""
