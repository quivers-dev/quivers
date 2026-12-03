"""Grammars the lexicon-expansion tests share.

`SEMANTICS` declares a typed lambda calculus, its typing judgment, and the
meta computation `coord`, which builds generalized conjunction by recursion
on a semantic type. `coordination_grammar` writes one CCG over them twice:
with a hand-written entry for "and" at each of six conjoinable categories,
and with one polymorphic entry whose meaning `coord` synthesizes.
"""

from __future__ import annotations

SEMANTICS = """object Word : FinSet 16

syntax Sem
    sorts
        Term : object
        Type : object
    constructors
        E : -> Type
        T : -> Type
        Arr : Type, Type -> Type
        Lam : (x : Term).Term -> Term
        App : Term, Term -> Term
        And : Term, Term -> Term
        john : -> Term
        mary : -> Term
        sleeps : -> Term
        snores : -> Term
        sees : -> Term
        likes : -> Term
        dog : -> Term
        cat : -> Term
        big : -> Term
        old : -> Term
        quickly : -> Term
        loudly : -> Term

judgment Ty(ctx : Context[Type] in, t : Term in, ty : Type out)
    rule var : lookup(ctx, i, A) |- Ty(ctx, Term.var(i), A)
    rule lam : Ty((ctx, x : A), M[x], B) |- Ty(ctx, Lam(x. M[x]), Arr(A, B))
    rule app : Ty(ctx, F, Arr(A, B)), Ty(ctx, N, A) |- Ty(ctx, App(F, N), B)
    rule and : Ty(ctx, P, T), Ty(ctx, Q, T) |- Ty(ctx, And(P, Q), T)
    rule john : |- Ty(ctx, john, E)
    rule mary : |- Ty(ctx, mary, E)
    rule sleeps : |- Ty(ctx, sleeps, Arr(E, T))
    rule snores : |- Ty(ctx, snores, Arr(E, T))
    rule sees : |- Ty(ctx, sees, Arr(E, Arr(E, T)))
    rule likes : |- Ty(ctx, likes, Arr(E, Arr(E, T)))
    rule dog : |- Ty(ctx, dog, Arr(E, T))
    rule cat : |- Ty(ctx, cat, Arr(E, T))
    rule big : |- Ty(ctx, big, Arr(Arr(E, T), Arr(E, T)))
    rule old : |- Ty(ctx, old, Arr(Arr(E, T), Arr(E, T)))
    rule quickly : |- Ty(ctx, quickly, Arr(Arr(E, T), Arr(E, T)))
    rule loudly : |- Ty(ctx, loudly, Arr(Arr(E, T), Arr(E, T)))

# Pointwise conjunction of two meanings at a type ending in T.
meta define conj(t : SynValue, m : SynValue, n : SynValue, depth : Int) : SynValue !{refusal} =
    case t
        ValueCall("Arr", SeqCons(_, SeqCons(result, SeqNil))) =>
            let x = "x" + string(depth)
            let left = ValueCall("App", SeqCons(m, SeqCons(ValueVar(x), SeqNil)))
            let right = ValueCall("App", SeqCons(n, SeqCons(ValueVar(x), SeqNil)))
            let body <- conj(result, left, right, depth + 1)
            return ValueCall("Lam", SeqCons(ValueVar(x), SeqCons(body, SeqNil)))
        ValueVar("T") =>
            return ValueCall("And", SeqCons(m, SeqCons(n, SeqNil)))
        _ =>
            let refused <- refuse[SynValue]("generalized conjunction needs a type ending in T")
            return refused

# Generalized conjunction: the right conjunct first, as forward application
# feeds it to the coordinator.
meta define coord(t : SynValue) : SynValue !{refusal} =
    let body <- conj(t, ValueVar("p"), ValueVar("q"), 0)
    return ValueCall("Lam", SeqCons(ValueVar("q"), SeqCons(ValueCall("Lam", SeqCons(ValueVar("p"), SeqCons(body, SeqNil))), SeqNil)))
"""
"""A typed lambda calculus, its typing judgment, and generalized conjunction."""

HEADER = """deduction Coord : Word -> Word [start=S, depth=3]
    atoms S, NP, N, span, Fwd, Bwd, Lam, App, And, john, mary, sleeps, snores, sees, likes, dog, cat, big, old, quickly, loudly
    binders Lam
    semantics Ty
        S => T
        NP => E
        N => Arr(E, T)
        Fwd(A, B) => Arr(B, A)
        Bwd(A, B) => Arr(B, A)
    rule fwd : span(I, K, Fwd(X, Y), F), span(K, J, Y, G) |- span(I, J, X, App(F, G)) #[learnable]
    rule bwd : span(I, K, Y, G), span(K, J, Bwd(X, Y), F) |- span(I, J, X, App(F, G)) #[learnable]
    lexicon
        "john" : NP = john
        "mary" : NP = mary
        "sleeps" : Bwd(S, NP) = sleeps
        "snores" : Bwd(S, NP) = snores
        "sees" : Fwd(Bwd(S, NP), NP) = sees
        "likes" : Fwd(Bwd(S, NP), NP) = likes
        "dog" : N = dog
        "cat" : N = cat
        "big" : Fwd(N, N) = big
        "old" : Fwd(N, N) = old
        "quickly" : Bwd(Bwd(S, NP), Bwd(S, NP)) = quickly
        "loudly" : Bwd(Bwd(S, NP), Bwd(S, NP)) = loudly
"""
"""The coordination grammar's header, rules, and monomorphic lexicon."""

AT_T = "Lam(q, Lam(p, And(p, q)))"
AT_ET = "Lam(q, Lam(p, Lam(x0, And(App(p, x0), App(q, x0)))))"
AT_EET = (
    "Lam(q, Lam(p, Lam(x0, Lam(x1, And(App(App(p, x0), x1), App(App(q, x0), x1))))))"
)
AT_ETET = (
    "Lam(q, Lam(p, Lam(x0, Lam(x1, And(App(App(p, x0), x1), App(App(q, x0), x1))))))"
)

SIX_ENTRIES = f"""        "and" : Fwd(Bwd(S, S), S) = {AT_T} #[learnable, shared = and_weight]
        "and" : Fwd(Bwd(N, N), N) = {AT_ET} #[learnable, shared = and_weight]
        "and" : Fwd(Bwd(Bwd(S, NP), Bwd(S, NP)), Bwd(S, NP)) = {AT_ET} #[learnable, shared = and_weight]
        "and" : Fwd(Bwd(Fwd(Bwd(S, NP), NP), Fwd(Bwd(S, NP), NP)), Fwd(Bwd(S, NP), NP)) = {AT_EET} #[learnable, shared = and_weight]
        "and" : Fwd(Bwd(Fwd(N, N), Fwd(N, N)), Fwd(N, N)) = {AT_ETET} #[learnable, shared = and_weight]
        "and" : Fwd(Bwd(Bwd(Bwd(S, NP), Bwd(S, NP)), Bwd(Bwd(S, NP), Bwd(S, NP))), Bwd(Bwd(S, NP), Bwd(S, NP))) = {AT_ETET} #[learnable, shared = and_weight]
"""
"""Generalized conjunction written out at each of the six conjoinable categories."""

POLYMORPHIC_ENTRY = """        "and" : ∀ X in Conj. Fwd(Bwd(X, X), X) = coord[X] #[learnable]
"""
"""One polymorphic entry for "and", its meaning synthesized by `coord`."""

SETS = """    categories Arg = NP, N, Bwd(S, NP)
    categories Conj = S, N, Bwd(Conj, Arg), Fwd(Conj, Arg)
"""
"""The conjoinable categories: those ending in S or N, over three argument categories."""


def coordination_grammar(*, polymorphic: bool) -> str:
    """The coordination grammar, with six entries or one polymorphic entry.

    Parameters
    ----------
    polymorphic : bool
        Whether "and" is one polymorphic entry.

    Returns
    -------
    str
        The module's source.
    """
    header = HEADER
    if polymorphic:
        header = header.replace("    semantics Ty\n", SETS + "    semantics Ty\n")
    entries = POLYMORPHIC_ENTRY if polymorphic else SIX_ENTRIES
    return SEMANTICS + "\n" + header + entries


SENTENCES = (
    "john sleeps and mary snores",
    "john sleeps and snores",
    "john sees and likes mary",
    "john sees mary and likes mary",
    "big and old dog sleeps",
    "john sleeps quickly and loudly",
    "john sleeps and mary snores and john sleeps",
    "big and old and big dog sleeps",
    "john and mary sleeps",
    "sleeps and",
)
"""Coordinated sentences, two of them ungrammatical (NP is not conjoinable)."""
