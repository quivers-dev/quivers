"""CCG application and composition up to degree two, by hand and by schemata."""

from __future__ import annotations

LEXICON = """\
    lexicon
        "Mary" : NP = mary
        "Sue" : NP = sue
        "books" : NP = books
        "might" : Fwd(Bwd(S, NP), Bwd(S, NP)) = might
        "give" : Fwd(Fwd(Bwd(S, NP), NP), NP) = give
        "slowly" : Bwd(Bwd(S, NP), Bwd(S, NP)) = slowly
        "probably" : Fwd(S, S) = probably
        "sleeps" : Bwd(S, NP) = sleeps
        "today" : Bwd(S, S) = today
"""

SENTENCES: tuple[tuple[str, ...], ...] = (
    ("Mary", "sleeps"),
    ("Mary", "might", "give", "Sue", "books"),
    ("Mary", "probably", "sleeps", "today"),
    ("Mary", "give", "Sue", "books", "slowly"),
    ("give", "Mary"),
)

HEADER = """\
object Word : FinSet 32

deduction CCG : Word -> Word [start=S, depth=7]
    atoms S, NP, N, Fwd, Bwd, span, mary, sue, books, might, give, slowly, probably, sleeps, today
"""

HAND = (
    HEADER
    + """\
    rule fwd_app : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X)
    rule fwd_comp : span(I, K, Fwd(X, Y)), span(K, J, Fwd(Y, Z1)) |- span(I, J, Fwd(X, Z1))
    rule fwd_xcomp : span(I, K, Fwd(X, Y)), span(K, J, Bwd(Y, Z1)) |- span(I, J, Bwd(X, Z1))
    rule fwd_comp2 : span(I, K, Fwd(X, Y)), span(K, J, Fwd(Fwd(Y, Z1), Z2)) |- span(I, J, Fwd(Fwd(X, Z1), Z2))
    rule fwd_xcomp2 : span(I, K, Fwd(X, Y)), span(K, J, Bwd(Bwd(Y, Z1), Z2)) |- span(I, J, Bwd(Bwd(X, Z1), Z2))
    rule bwd_app : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X)
    rule bwd_xcomp : span(I, K, Fwd(Y, Z1)), span(K, J, Bwd(X, Y)) |- span(I, J, Fwd(X, Z1))
    rule bwd_comp : span(I, K, Bwd(Y, Z1)), span(K, J, Bwd(X, Y)) |- span(I, J, Bwd(X, Z1))
    rule bwd_xcomp2 : span(I, K, Fwd(Fwd(Y, Z1), Z2)), span(K, J, Bwd(X, Y)) |- span(I, J, Fwd(Fwd(X, Z1), Z2))
    rule bwd_comp2 : span(I, K, Bwd(Bwd(Y, Z1), Z2)), span(K, J, Bwd(X, Y)) |- span(I, J, Bwd(Bwd(X, Z1), Z2))
"""
    + LEXICON
)

SCHEMATA = (
    "index Dir = Fwd | Bwd\n\n"
    + HEADER
    + """\
    rule forward[n : Nat, e : Dir] : span(I, K, Fwd(X, Y)), span(K, J, Y |e Z ... n) |- span(I, J, X |e Z ... n)
    rule backward[n : Nat, e : Dir] : span(I, K, Y |e Z ... n), span(K, J, Bwd(X, Y)) |- span(I, J, X |e Z ... n)
    rules forward[n <= 2] where n > 0 || e == Fwd, backward[n <= 2] where n > 0 || e == Bwd
"""
    + LEXICON
)
