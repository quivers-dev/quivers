"""Shared CCG sources: one monolithic deduction and its composition from parts.

The monolithic deduction is the gallery's weighted CCG. The composed one
declares the same grammar as an application core, a composition signature
extending it, and two lexicon modules typed against the core, so the
composed deduction must denote exactly the monolithic one.
"""

from __future__ import annotations

SENTENCES: tuple[tuple[str, ...], ...] = (
    ("the", "cat", "sleeps"),
    ("the", "dog", "whom", "Mary", "saw", "sleeps"),
    ("the", "cat", "that", "sleeps", "today", "purrs"),
    ("Mary", "probably", "sleeps"),
    ("Mary", "saw", "yesterday", "the", "cat"),
    ("cat", "the", "sleeps"),
)
"""One sentence per combinator, and one with no derivation."""

MONOLITHIC = """\
object Term : FinSet 16

deduction CCG : Term -> Term [start=S, depth=6]
    atoms NP, S, N, Fwd, Bwd, span, the, cat, dog, mary, saw, sleeps, purrs, whom, that, probably, today, yesterday
    rule fwd_app : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X) #[learnable]
    rule bwd_app : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X) #[learnable]
    rule fwd_comp : span(I, K, Fwd(X, Y)), span(K, J, Fwd(Y, Z)) |- span(I, J, Fwd(X, Z)) #[learnable]
    rule bwd_comp : span(I, K, Bwd(Y, Z)), span(K, J, Bwd(X, Y)) |- span(I, J, Bwd(X, Z)) #[learnable]
    rule fwd_xcomp : span(I, K, Fwd(X, Y)), span(K, J, Bwd(Y, Z)) |- span(I, J, Bwd(X, Z)) #[learnable]
    rule bwd_xcomp : span(I, K, Fwd(Y, Z)), span(K, J, Bwd(X, Y)) |- span(I, J, Fwd(X, Z)) #[learnable]
    lexicon
        "the" : Fwd(NP, N) = the #[learnable]
        "cat" : N = cat #[learnable]
        "dog" : N = dog #[learnable]
        "Mary" : NP = mary #[learnable]
        "Mary" : Fwd(S, Bwd(S, NP)) = mary #[learnable]
        "saw" : Fwd(Bwd(S, NP), NP) = saw #[learnable]
        "sleeps" : Bwd(S, NP) = sleeps #[learnable]
        "purrs" : Bwd(S, NP) = purrs #[learnable]
        "whom" : Fwd(Bwd(N, N), Fwd(S, NP)) = whom #[learnable]
        "that" : Fwd(Bwd(N, N), Bwd(S, NP)) = that #[learnable]
        "probably" : Fwd(S, S) = probably #[learnable]
        "today" : Bwd(S, S) = today #[learnable]
        "yesterday" : Bwd(Bwd(S, NP), Bwd(S, NP)) = yesterday #[learnable]
"""

PARTS = """\
object Term : FinSet 16

deduction signature CCGCore
    atoms NP, S, N, Fwd, Bwd, span
    rule fwd_app : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X) #[learnable]
    rule bwd_app : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X) #[learnable]

deduction signature Composition
    extends CCGCore
    rule fwd_comp : span(I, K, Fwd(X, Y)), span(K, J, Fwd(Y, Z)) |- span(I, J, Fwd(X, Z)) #[learnable]
    rule bwd_comp : span(I, K, Bwd(Y, Z)), span(K, J, Bwd(X, Y)) |- span(I, J, Bwd(X, Z)) #[learnable]
    rule fwd_xcomp : span(I, K, Fwd(X, Y)), span(K, J, Bwd(Y, Z)) |- span(I, J, Bwd(X, Z)) #[learnable]
    rule bwd_xcomp : span(I, K, Fwd(Y, Z)), span(K, J, Bwd(X, Y)) |- span(I, J, Fwd(X, Z)) #[learnable]

lexicon Nominals for CCGCore
    atoms the, cat, dog, mary
    "the" : Fwd(NP, N) = the #[learnable]
    "cat" : N = cat #[learnable]
    "dog" : N = dog #[learnable]
    "Mary" : NP = mary #[learnable]
    "Mary" : Fwd(S, Bwd(S, NP)) = mary #[learnable]

lexicon Verbals for CCGCore
    atoms saw, sleeps, purrs, whom, that, probably, today, yesterday
    "saw" : Fwd(Bwd(S, NP), NP) = saw #[learnable]
    "sleeps" : Bwd(S, NP) = sleeps #[learnable]
    "purrs" : Bwd(S, NP) = purrs #[learnable]
    "whom" : Fwd(Bwd(N, N), Fwd(S, NP)) = whom #[learnable]
    "that" : Fwd(Bwd(N, N), Bwd(S, NP)) = that #[learnable]
    "probably" : Fwd(S, S) = probably #[learnable]
    "today" : Bwd(S, S) = today #[learnable]
    "yesterday" : Bwd(Bwd(S, NP), Bwd(S, NP)) = yesterday #[learnable]

deduction CCG : Term -> Term [start=S, depth=6]
    extends CCGCore, Composition
    lexicon Nominals, Verbals
"""
